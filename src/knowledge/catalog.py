"""Per-workspace catalog. The published generation is the retrieval commit point."""

import json
import sqlite3
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

from src.rag.chunking import Chunking
from src.rag.document_upload import FILE_TYPES, MAX_DOCUMENT_BYTES
from src.rag.retriever_setup import get_vectorstore
from src.storage import database

SCHEMA = """
CREATE TABLE bases (
    id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
INSERT INTO bases (id,name) VALUES ('default','Default');
CREATE TABLE documents (
    id TEXT PRIMARY KEY, base_id TEXT NOT NULL REFERENCES bases(id), name TEXT NOT NULL,
    display_name TEXT NOT NULL, mime TEXT NOT NULL, size INTEGER, digest TEXT, original BLOB,
    family TEXT NOT NULL, version INTEGER NOT NULL, description TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    generation TEXT, pages INTEGER, chunks INTEGER NOT NULL DEFAULT 0, deleted INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX content_in_base ON documents(base_id,digest) WHERE deleted=0;
CREATE TABLE jobs (
    id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id),
    status TEXT NOT NULL DEFAULT 'queued', progress INTEGER NOT NULL DEFAULT 0, error TEXT,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX one_open_job ON jobs(document_id)
WHERE status IN ('queued','parsing','chunking','embedding','indexing');
PRAGMA user_version = 1;
"""


@contextmanager
def catalog(library):
    with database(library / "catalog.sqlite3") as db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("PRAGMA user_version").fetchone()[0]:
            for statement in SCHEMA.strip().split(";"):
                if statement.strip():
                    db.execute(statement)
        if db.execute("PRAGMA user_version").fetchone()[0] == 1:
            db.execute("ALTER TABLE jobs ADD COLUMN chunk_config TEXT")
            db.execute("ALTER TABLE documents ADD COLUMN chunk_config TEXT")
            db.execute("PRAGMA user_version = 2")
        if db.execute("PRAGMA user_version").fetchone()[0] == 2:
            db.execute("ALTER TABLE documents ADD COLUMN extraction TEXT")
            db.execute("ALTER TABLE jobs ADD COLUMN extraction TEXT")
            db.execute("ALTER TABLE jobs ADD COLUMN detail TEXT")
            db.execute("PRAGMA user_version = 3")
        if db.execute("PRAGMA user_version").fetchone()[0] == 3:
            db.execute("ALTER TABLE documents ADD COLUMN source_url TEXT")
            db.execute("ALTER TABLE documents ADD COLUMN captured_at TEXT")
            db.execute("PRAGMA user_version = 4")
        yield db


def require(row):
    if row is None:
        raise HTTPException(404, "Resource not found in your workspace.")
    return row


def base(db, base_id):
    return require(db.execute("SELECT * FROM bases WHERE id=?", (base_id,)).fetchone())


def document(db, document_id):
    return require(db.execute("SELECT * FROM documents WHERE id=? AND deleted=0", (document_id,)).fetchone())


def migrate_legacy(library, db):
    store = get_vectorstore(library)
    if store is None:
        return
    records = {}
    for key in store.index_to_docstore_id.values():
        item = store.docstore.search(key)
        meta = item.metadata
        if meta.get("generation"):
            continue
        doc_id = meta["document_id"]
        count, page = records.get(doc_id, (0, 0))
        records[doc_id] = count + 1, max(page, meta.get("page") or 0)
    for key in store.index_to_docstore_id.values():
        meta = store.docstore.search(key).metadata
        if meta.get("generation") or meta["document_id"] not in records:
            continue
        doc_id, name = meta["document_id"], meta["source"]
        count, pages = records.pop(doc_id)
        db.execute(
            """INSERT OR IGNORE INTO documents
            (id,base_id,name,display_name,mime,family,version,generation,pages,chunks)
            VALUES (?,'default',?,?,?,?,1,'legacy',?,?)""",
            (doc_id, name, name, FILE_TYPES.get(Path(name).suffix.lower(), "application/octet-stream"),
             doc_id, pages or None, count),
        )


def queue(db, doc_id, config=None):
    job_id = uuid4().hex
    try:
        db.execute("INSERT INTO jobs(id,document_id,chunk_config) VALUES (?,?,?)",
                   (job_id, doc_id, config.model_dump_json() if config else None))
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "This document already has an active job.") from exc
    return job_id


def enqueue(db, base_id, name, data, parent=None, config=None):
    base(db, base_id)
    name = Path(name).name
    ext = Path(name).suffix.lower()
    if ext not in FILE_TYPES or not data:
        raise HTTPException(422, "Upload a nonempty PDF, TXT, Markdown, DOCX, CSV or XLSX file.")
    if len(data) > MAX_DOCUMENT_BYTES:
        raise HTTPException(413, "Files must be at most 8 MiB.")
    digest = sha256(data).hexdigest()
    existing = db.execute(
        "SELECT id FROM documents WHERE base_id=? AND digest=? AND deleted=0", (base_id, digest),
    ).fetchone()
    if existing:
        return {"id": existing["id"], "duplicate": True, "job_id": None}
    doc_id = uuid4().hex
    family, version = doc_id, 1
    if parent:
        previous = document(db, parent)
        if previous["base_id"] != base_id:
            raise HTTPException(409, "Upload the new version to the same knowledge base.")
        if config is None and previous["chunk_config"]:
            config = Chunking.model_validate_json(previous["chunk_config"])
        family = previous["family"]
        version = db.execute("SELECT MAX(version)+1 FROM documents WHERE family=?", (family,)).fetchone()[0]
    db.execute(
        """INSERT INTO documents(id,base_id,name,display_name,mime,size,digest,original,family,version)
        VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (doc_id, base_id, name, name, FILE_TYPES[ext], len(data), digest, data, family, version),
    )
    return {"id": doc_id, "duplicate": False, "job_id": queue(db, doc_id, config)}


def describe(db, row):
    result = {key: row[key] for key in row.keys() if key not in {"original", "deleted"}}
    result["tags"] = json.loads(row["tags"])
    job = db.execute("SELECT * FROM jobs WHERE document_id=? ORDER BY rowid DESC LIMIT 1", (row["id"],)).fetchone()
    result["job"] = dict(job) if job else None
    result["extraction"] = json.loads(row["extraction"]) if row["extraction"] else None
    if job:
        result["job"]["extraction"] = json.loads(job["extraction"]) if job["extraction"] else None
    result["status"] = job["status"] if job else "completed"
    result["file_type"] = Path(row["name"]).suffix.lower().lstrip(".")
    result["download_available"] = row["size"] is not None
    result["embedding_model"] = "sentence-transformers/all-MiniLM-L6-v2"
    result["parser_version"] = "2" if row["extraction"] else ("1" if row["generation"] != "legacy" else "legacy")
    result["chunking"] = json.loads(row["chunk_config"]) if row["chunk_config"] else Chunking().model_dump()
    result["index_version"] = "chunking-v1"
    result.pop("chunk_config", None)
    return result


def selection(library, base_ids=None):
    with catalog(library) as db:
        migrate_legacy(library, db)
        for base_id in base_ids or []:
            base(db, base_id)
        return {
            row["id"]: row["generation"] for row in db.execute(
                "SELECT id,base_id,generation FROM documents WHERE deleted=0 AND generation IS NOT NULL"
            ) if base_ids is None or row["base_id"] in base_ids
        }


def visible(metadata, generations):
    doc_id = metadata["document_id"]
    return doc_id in generations and generations[doc_id] == metadata.get("generation", "legacy")
