"""Durable local indexing worker with one active process per data root."""

import fcntl
import json
import logging
from contextlib import asynccontextmanager
from threading import Event, Thread

from fastapi import HTTPException

from src import storage
from src.knowledge.catalog import catalog
from src.rag.chunking import Chunking
from src.rag.document_upload import chunk_document, parse_document
from src.rag.retriever_setup import add_passages, remove_stale_passages

ACTIVE = ("queued", "parsing", "chunking", "embedding", "indexing")
logger = logging.getLogger(__name__)


class Cancelled(Exception):
    pass


def advance(library, job_id, status, progress):
    with catalog(library) as db:
        changed = db.execute(
            """UPDATE jobs SET status=?,progress=?,updated_at=CURRENT_TIMESTAMP
            WHERE id=? AND status NOT IN ('cancelled','failed','completed')""",
            (status, progress, job_id),
        ).rowcount
        if not changed:
            raise Cancelled


def run_one(library):
    with catalog(library) as db:
        job = db.execute("""
            SELECT j.id AS job_id,d.id,d.name,d.original,d.source_url,d.captured_at,j.chunk_config FROM jobs j JOIN documents d ON d.id=j.document_id
            WHERE j.status='queued' AND d.deleted=0 ORDER BY j.rowid LIMIT 1
        """).fetchone()
        if job is None:
            return False
        db.execute("UPDATE jobs SET status='parsing',progress=10 WHERE id=?", (job["job_id"],))
    job_id, doc_id = job["job_id"], job["id"]
    report = {}

    def parse_progress(page, total, scan):
        advance(library, job_id, "parsing", 10 + int((page - 1) / total * 14))
        with catalog(library) as db:
            db.execute("UPDATE jobs SET detail=? WHERE id=?",
                       (f"{'OCR' if scan else 'Reading text and tables'} · page {page} of {total}", job_id))

    try:
        pages = parse_document(job["name"], job["original"], {
            "source": job["name"], "document_id": doc_id, "generation": job_id,
            **({"source_url": job["source_url"], "captured_at": job["captured_at"]} if job["source_url"] else {}),
        }, report, parse_progress)
        advance(library, job_id, "chunking", 25)
        config = Chunking.model_validate_json(job["chunk_config"]) if job["chunk_config"] else Chunking()
        chunks = chunk_document(pages, config)
        advance(library, job_id, "embedding", 45)
        add_passages(library, chunks, [f"{job_id}:{i}" for i in range(len(chunks))],
                     before_write=lambda: advance(library, job_id, "indexing", 85))
        published = False
        with catalog(library) as db:
            if db.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()[0] != "cancelled":
                count = report["pages"] if job["name"].lower().endswith((".pdf", ".png", ".jpg", ".jpeg")) else None
                db.execute("UPDATE documents SET generation=?,pages=?,chunks=?,chunk_config=?,extraction=? WHERE id=? AND deleted=0",
                           (job_id, count, len(chunks), config.model_dump_json(), json.dumps(report), doc_id))
                db.execute("""UPDATE jobs SET status='completed',progress=100,detail=NULL,extraction=?,updated_at=CURRENT_TIMESTAMP
                              WHERE id=?""", (json.dumps(report), job_id))
                published = True
        if published:
            try:
                remove_stale_passages(library, doc_id, job_id)
            except Exception:
                logger.exception("Could not prune old vectors for %s", doc_id)
    except Cancelled:
        pass
    except Exception as exc:
        if not isinstance(exc, HTTPException):
            logger.exception("Indexing failed for job %s", job_id)
        message = str(exc.detail) if isinstance(exc, HTTPException) else "Indexing failed. Check the server logs."
        with catalog(library) as db:
            db.execute("""UPDATE jobs SET status='failed',error=?,detail=NULL,extraction=?,updated_at=CURRENT_TIMESTAMP
                          WHERE id=? AND status!='cancelled'""", (message, json.dumps(report), job_id))
    return True


def work(stop):
    root = storage.DATA_DIR
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".index-worker.lock").open("a") as lock:
        while not stop.is_set():
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                stop.wait(1)
        recovered = set()
        while not stop.is_set():
            worked = False
            for path in (root / "users").glob("*/catalog.sqlite3"):
                library = path.parent
                try:
                    if library not in recovered:
                        with catalog(library) as db:
                            db.execute("""UPDATE jobs SET status='queued',progress=0
                                WHERE status IN ('parsing','chunking','embedding','indexing')""")
                        recovered.add(library)
                    worked = run_one(library) or worked
                except Exception:
                    logger.exception("Background indexing loop failed")
            if not worked:
                stop.wait(.4)


@asynccontextmanager
async def lifespan(app):
    stop = Event()
    worker = Thread(target=work, args=(stop,), daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=2)
