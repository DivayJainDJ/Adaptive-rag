"""Authenticated knowledge base, document and indexing job APIs."""

import json
from concurrent.futures import TimeoutError
from datetime import datetime, timezone
from time import monotonic
from urllib.parse import quote, urlsplit
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field, StringConstraints, ValidationError
from typing import Annotated, Literal

from src.api.routes import SignedIn
from src.knowledge.catalog import base, catalog, describe, document, enqueue, migrate_legacy, queue, require, visible
from src.knowledge.worker import ACTIVE
from src.rag.chunking import Chunking
from src.rag.document_upload import MAX_DOCUMENT_BYTES
from src.rag.retriever_setup import get_vectorstore
from src.rag.web_retrieval import article, checked_url, submit, WebError
from src.storage import user_library

router = APIRouter(prefix="/knowledge", tags=["Knowledge"])
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Tag = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=50)]


class BaseInput(BaseModel):
    name: Name
    description: str = Field(default="", max_length=2000)


class DocumentUpdate(BaseModel):
    display_name: Name | None = None
    description: str | None = Field(default=None, max_length=2000)
    tags: list[Tag] | None = Field(default=None, max_length=20)
    base_id: Name | None = None


JobStatus = Literal["queued", "parsing", "chunking", "embedding", "indexing",
                    "completed", "failed", "cancelled"]


class JobRecord(BaseModel):
    id: str
    document_id: str
    status: JobStatus
    progress: int
    error: str | None
    updated_at: str
    detail: str | None = None
    extraction: dict | None = None


class BaseRecord(BaseInput):
    id: str
    created_at: str
    updated_at: str


class BaseSummary(BaseRecord):
    document_count: int
    statuses: dict[str, int]


class Bases(BaseModel):
    bases: list[BaseSummary]


class DocumentRecord(BaseModel):
    id: str
    base_id: str
    name: str
    display_name: str
    mime: str
    size: int | None
    digest: str | None
    family: str
    version: int
    description: str
    tags: list[str]
    created_at: str
    generation: str | None
    pages: int | None
    chunks: int
    job: JobRecord | None
    status: JobStatus
    file_type: str
    download_available: bool
    embedding_model: str
    parser_version: str
    index_version: str
    chunking: Chunking
    extraction: dict | None = None
    source_url: str | None = None
    captured_at: str | None = None


class Documents(BaseModel):
    documents: list[DocumentRecord]


class Versions(BaseModel):
    versions: list[DocumentRecord]


class QueuedItem(BaseModel):
    filename: str
    id: str
    duplicate: bool
    job_id: str | None


class RejectedItem(BaseModel):
    filename: str
    status: int
    error: str


class BatchResult(BaseModel):
    files: list[QueuedItem | RejectedItem]


class JobAccepted(BaseModel):
    job_id: str


@router.get("/bases", response_model=Bases)
def bases(session: SignedIn):
    library = user_library(session.user_id)
    with catalog(library) as db:
        migrate_legacy(library, db)
        rows = [dict(row) for row in db.execute("SELECT * FROM bases ORDER BY name")]
        for row in rows:
            docs = live_rows(db, row["id"])
            row["document_count"] = len(docs)
            statuses = [describe(db, doc)["status"] for doc in docs]
            row["statuses"] = {name: statuses.count(name) for name in set(statuses)}
    return {"bases": rows}


@router.post("/bases", status_code=201, response_model=BaseRecord)
def create_base(body: BaseInput, session: SignedIn):
    with catalog(user_library(session.user_id)) as db:
        if db.execute("SELECT 1 FROM bases WHERE name=?", (body.name,)).fetchone():
            raise HTTPException(409, "A knowledge base already has that name.")
        item_id = uuid4().hex
        db.execute("INSERT INTO bases(id,name,description) VALUES (?,?,?)", (item_id, body.name, body.description))
        return dict(base(db, item_id))


@router.put("/bases/{base_id}", response_model=BaseRecord)
def update_base(base_id: str, body: BaseInput, session: SignedIn):
    with catalog(user_library(session.user_id)) as db:
        base(db, base_id)
        if db.execute("SELECT 1 FROM bases WHERE name=? AND id!=?", (body.name, base_id)).fetchone():
            raise HTTPException(409, "A knowledge base already has that name.")
        db.execute("UPDATE bases SET name=?, description=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",
                   (body.name, body.description, base_id))
        return dict(base(db, base_id))


def remove(db, doc_id):
    db.execute("""UPDATE jobs SET status='cancelled',updated_at=CURRENT_TIMESTAMP WHERE document_id=?
        AND status IN ('queued','parsing','chunking','embedding','indexing')""", (doc_id,))
    db.execute("UPDATE documents SET deleted=1,original=NULL,extraction=NULL WHERE id=?", (doc_id,))


@router.delete("/bases/{base_id}")
def delete_base(base_id: str, session: SignedIn):
    library = user_library(session.user_id)
    with catalog(library) as db:
        base(db, base_id)
        if base_id == "default":
            raise HTTPException(409, "The default knowledge base cannot be removed.")
        for row in live_rows(db, base_id):
            remove(db, row["id"])
        db.execute("UPDATE documents SET base_id='default' WHERE base_id=?", (base_id,))
        db.execute("DELETE FROM bases WHERE id=?", (base_id,))
    return {"deleted": True}


def live_rows(db, base_id=None):
    return db.execute(
        """SELECT id,base_id,name,display_name,mime,size,digest,family,version,description,
           tags,created_at,generation,pages,chunks,chunk_config,extraction,source_url,captured_at FROM documents WHERE deleted=0
           AND (? IS NULL OR base_id=?) ORDER BY display_name,version DESC,id""",
        (base_id, base_id),
    ).fetchall()


@router.get("/documents", response_model=Documents)
def documents(session: SignedIn, base_id: str | None = None, search: str = "",
              file_type: str = "", status: str = "", tag: str = ""):
    library = user_library(session.user_id)
    with catalog(library) as db:
        migrate_legacy(library, db)
        if base_id is not None:
            base(db, base_id)
        items = [describe(db, row) for row in live_rows(db, base_id)]
    return {"documents": [item for item in items if
            (not search or search.casefold() in (item["display_name"] + " " + item["description"]).casefold())
            and (not file_type or item["file_type"] == file_type.lower().lstrip("."))
            and (not status or item["status"] == status)
            and (not tag or tag.casefold() in {value.casefold() for value in item["tags"]})]}


@router.post("/documents/batch", status_code=202, response_model=BatchResult)
def batch(session: SignedIn, files: list[UploadFile] = File(...),
          base_id: str = Form("default"), parent_id: str | None = Form(None),
          chunking: str | None = Form(None)):
    try:
        config = Chunking.model_validate_json(chunking) if chunking else None
    except ValidationError as exc:
        raise HTTPException(422, "Invalid chunking configuration.") from exc
    if len(files) > 20 or (parent_id and len(files) != 1):
        raise HTTPException(422, "Upload up to 20 files, or one file for a new version.")
    library = user_library(session.user_id)
    with catalog(library) as db:
        migrate_legacy(library, db)
        base(db, base_id)
        if parent_id:
            document(db, parent_id)
        results = []
        for upload in files:
            name = upload.filename or ""
            try:
                result = enqueue(db, base_id, name, upload.file.read(MAX_DOCUMENT_BYTES + 1), parent_id, config)
                results.append({"filename": name, **result})
            except HTTPException as exc:
                results.append({"filename": name, "status": exc.status_code, "error": exc.detail})
    return {"files": results}


class WebsiteInput(BaseModel):
    url: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=2048)]
    base_id: Name = "default"


@router.post("/website", status_code=202)
def ingest_website(body: WebsiteInput, session: SignedIn):
    library = user_library(session.user_id)
    with catalog(library) as db:
        base(db, body.base_id)
    try:
        safe_url = checked_url(body.url)
        # Do not retain or forward arbitrary query parameters such as session URLs.
        if urlsplit(safe_url).query:
            raise WebError("Remove query parameters from the public URL.")
        future = submit(article, safe_url, monotonic() + 10)
        if future is None:
            raise HTTPException(429, "Web retrieval is busy. Try again shortly.")
        final, _, paragraphs = future.result(timeout=11)
        if urlsplit(final).query or not paragraphs:
            raise WebError("No usable public article text was found.")
    except TimeoutError as exc:
        raise HTTPException(504, "The website did not finish loading.") from exc
    except (WebError, OSError) as exc:
        raise HTTPException(422, str(exc) if isinstance(exc, WebError) else "The website could not be reached.") from exc
    name = (urlsplit(final).hostname or "website")[:120] + ".txt"
    with catalog(library) as db:
        base(db, body.base_id)
        previous = db.execute("SELECT id FROM documents WHERE source_url=? AND base_id=? AND deleted=0 "
                              "ORDER BY version DESC LIMIT 1", (final, body.base_id)).fetchone()
        result = enqueue(db, body.base_id, name, "\n\n".join(paragraphs).encode(), previous["id"] if previous else None)
        if not result["duplicate"]:
            db.execute("UPDATE documents SET source_url=?,captured_at=? WHERE id=?",
                       (final, datetime.now(timezone.utc).isoformat(), result["id"]))
    return result


@router.get("/documents/{doc_id}", response_model=DocumentRecord)
def details(doc_id: str, session: SignedIn):
    library = user_library(session.user_id)
    with catalog(library) as db:
        migrate_legacy(library, db)
        return describe(db, document(db, doc_id))


@router.patch("/documents/{doc_id}", response_model=DocumentRecord)
def update_document(doc_id: str, body: DocumentUpdate, session: SignedIn):
    library = user_library(session.user_id)
    with catalog(library) as db:
        migrate_legacy(library, db)
        row = document(db, doc_id)
        target = body.base_id or row["base_id"]
        base(db, target)
        if row["digest"] and db.execute(
            "SELECT 1 FROM documents WHERE base_id=? AND digest=? AND deleted=0 AND id!=?",
            (target, row["digest"], doc_id),
        ).fetchone():
            raise HTTPException(409, "The destination already contains this content.")
        db.execute("""UPDATE documents SET base_id=?, display_name=COALESCE(?, display_name),
                   description=COALESCE(?,description),tags=COALESCE(?,tags) WHERE id=?""",
                   (target, body.display_name, body.description,
                    json.dumps(body.tags) if body.tags is not None else None, doc_id))
        return describe(db, document(db, doc_id))


@router.get("/documents/{doc_id}/versions", response_model=Versions)
def versions(doc_id: str, session: SignedIn):
    library = user_library(session.user_id)
    with catalog(library) as db:
        migrate_legacy(library, db)
        family = document(db, doc_id)["family"]
        return {"versions": [describe(db, row) for row in live_rows(db) if row["family"] == family]}


@router.get("/documents/{doc_id}/preview")
def preview(doc_id: str, session: SignedIn):
    library = user_library(session.user_id)
    with catalog(library) as db:
        migrate_legacy(library, db)
        row = document(db, doc_id)
        generation = {doc_id: row["generation"]}
        extraction = json.loads(row["extraction"]) if row["extraction"] else None
    store = get_vectorstore(library)
    chunks, tables = [], {}
    for key in store.index_to_docstore_id.values() if store else []:
        passage = store.docstore.search(key)
        if not visible(passage.metadata, generation):
            continue
        meta = passage.metadata
        if "table_id" in meta:
            if meta["table_id"] not in tables and len(tables) >= 12:
                continue
            preview = tables.setdefault(meta["table_id"], {
                "id": meta["table_id"], "headers": meta.get("table_headers"), "method": meta["table_method"],
                "page": meta.get("page"), "sheet": meta.get("sheet"), "caption": meta.get("table_caption"), "rows": [],
            })
            if len(preview["rows"]) < 12 and "table_values" in meta:
                preview["rows"].append({"number": meta["row"], "cells": meta["table_values"], "exact": meta["table_exact"]})
        elif len(chunks) < 20:
            chunks.append({"text": passage.page_content, "metadata": meta})
    return {"passages": chunks, "tables": list(tables.values()), "extraction": extraction}


@router.get("/documents/{doc_id}/download")
def download(doc_id: str, session: SignedIn):
    with catalog(user_library(session.user_id)) as db:
        row = document(db, doc_id)
        if row["original"] is None:
            raise HTTPException(404, "The original file is unavailable.")
        return Response(row["original"], media_type="application/octet-stream", headers={
            "Content-Disposition": "attachment; filename*=UTF-8''" + quote(row["name"], safe=""),
        })


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str, session: SignedIn):
    library = user_library(session.user_id)
    with catalog(library) as db:
        migrate_legacy(library, db)
        document(db, doc_id)
        remove(db, doc_id)
    return {"deleted": True}


@router.post("/documents/{doc_id}/reindex", status_code=202, response_model=JobAccepted)
def reindex(doc_id: str, session: SignedIn, chunking: Chunking | None = None):
    library = user_library(session.user_id)
    with catalog(library) as db:
        migrate_legacy(library, db)
        current = document(db, doc_id)
        if current["original"] is None:
            raise HTTPException(409, "Upload the original file as a new version to index it.")
        if chunking is None and current["chunk_config"]:
            chunking = Chunking.model_validate_json(current["chunk_config"])
        return {"job_id": queue(db, doc_id, chunking)}


@router.get("/jobs/{job_id}", response_model=JobRecord)
def job(job_id: str, session: SignedIn):
    with catalog(user_library(session.user_id)) as db:
        result = dict(require(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()))
        result["extraction"] = json.loads(result["extraction"]) if result["extraction"] else None
        return result


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: str, session: SignedIn):
    with catalog(user_library(session.user_id)) as db:
        row = require(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
        if row["status"] not in ACTIVE:
            raise HTTPException(409, "Only active jobs can be cancelled.")
        db.execute("UPDATE jobs SET status='cancelled',updated_at=CURRENT_TIMESTAMP WHERE id=?", (job_id,))
    return {"cancelled": True}


@router.post("/jobs/{job_id}/retry", status_code=202, response_model=JobAccepted)
def retry(job_id: str, session: SignedIn):
    with catalog(user_library(session.user_id)) as db:
        row = require(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
        document(db, row["document_id"])
        if row["status"] not in {"failed", "cancelled"}:
            raise HTTPException(409, "Only failed or cancelled jobs can be retried.")
        return {"job_id": queue(db, row["document_id"],
                                Chunking.model_validate_json(row["chunk_config"]) if row["chunk_config"] else None)}
