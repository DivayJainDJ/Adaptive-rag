"""Workspace catalog and durable indexing integration checks."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest.mock import patch
import sys

from docx import Document
from fastapi.testclient import TestClient
from openpyxl import Workbook
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from eval.offline_check import FixtureEmbeddings, FixtureModel, create_user, headers, payload
from src import storage
from src.knowledge.catalog import catalog, enqueue
from src.knowledge import worker
from src.main import app
from src.rag import document_answers, retriever_setup
from src.rag.document_upload import upload_document


def wait(client, auth, job_id, expected="completed"):
    deadline = monotonic() + 60
    while monotonic() < deadline:
        job = payload(client.get(f"/knowledge/jobs/{job_id}", headers=auth))
        if job["status"] in {"completed", "failed", "cancelled"}:
            assert job["status"] == expected, job
            return job
        sleep(.15)
    raise AssertionError("Indexing job timed out")


def files():
    word = Document()
    word.add_heading("Manual", 1)
    word.add_paragraph("The documentation is private.")
    workbook = Workbook()
    workbook.active.title = "Hours"
    workbook.active.append(["Open", "9 AM"])
    writer = PdfWriter()
    page = writer.add_blank_page(300, 300)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 100 Td (Notify the on-call manager within 30 minutes.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    result = [("readme.md", b"# Hours\nOpen at 9 AM"), ("hours.csv", b"open,time\nyes,9 AM\n")]
    for name, save in [("manual.docx", word.save), ("hours.xlsx", workbook.save), ("policy.pdf", writer.write)]:
        buffer = BytesIO()
        save(buffer)
        result.append((name, buffer.getvalue()))
    return result


def batch(client, auth, base_id, inputs, parent=None):
    fields = {"base_id": base_id}
    if parent:
        fields["parent_id"] = parent
    return payload(client.post("/knowledge/documents/batch", headers=auth, data=fields,
                               files=[("files", (name, data)) for name, data in inputs]), 202)["files"]


def run():
    with TemporaryDirectory() as directory, ExitStack() as stack:
        stack.enter_context(patch.object(storage, "DATA_DIR", Path(directory)))
        if "--live" not in sys.argv:
            stack.enter_context(patch.object(retriever_setup, "get_embeddings", return_value=FixtureEmbeddings()))
            stack.enter_context(patch.object(document_answers, "get_local_llm", return_value=FixtureModel()))
        with TestClient(app) as client:
            auth = headers(create_user(client, "knowledge.test"))
            other = headers(create_user(client, "unrelated"))
            upload_document(Path(directory) / "users/1", "legacy.txt", b"Existing library content")
            legacy = payload(client.get("/knowledge/documents", headers=auth))["documents"][0]
            assert legacy["base_id"] == "default" and not legacy["download_available"]
            base_id = payload(client.post("/knowledge/bases", headers=auth, json={"name": "Policies"}), 201)["id"]
            payload(client.put(f"/knowledge/bases/{base_id}", headers=auth,
                               json={"name": "Handbook", "description": "Rules"}))
            assert not payload(client.get("/knowledge/documents", headers=other))["documents"]
            payload(client.get("/knowledge/documents", headers=other, params={"base_id": base_id}), 404)
            text = b"Notify the on-call manager within 30 minutes."
            with ThreadPoolExecutor(max_workers=3) as pool:
                attempts = list(pool.map(lambda _: batch(client, auth, base_id, [("policy.txt", text)])[0], range(3)))
            assert sum(not item["duplicate"] for item in attempts) == 1
            first = next(item for item in attempts if not item["duplicate"])
            wait(client, auth, first["job_id"])
            second = batch(client, auth, base_id, [("policy.txt", text + b" Confirmed.")], first["id"])[0]
            wait(client, auth, second["job_id"])
            assert len(payload(client.get(f"/knowledge/documents/{first['id']}/versions",
                                          headers=auth))["versions"]) == 2
            uploaded = batch(client, auth, "default", files() + [("bad.docx", b"bad"), ("bad.exe", b"a")])
            assert uploaded[-1]["status"] == 422
            for item in uploaded[:-2]:
                wait(client, auth, item["job_id"])
            failed = uploaded[-2]
            wait(client, auth, failed["job_id"], "failed")
            retry = payload(client.post(f"/knowledge/jobs/{failed['job_id']}/retry", headers=auth), 202)
            wait(client, auth, retry["job_id"], "failed")
            payload(client.get(f"/knowledge/jobs/{first['job_id']}", headers=other), 404)
            isolated = batch(client, other, "default", [("policy.txt", text)])[0]
            assert not isolated["duplicate"] and isolated["id"] != first["id"]
            wait(client, other, isolated["job_id"])
            original_parser = worker.parse_document
            entered, release = Event(), Event()

            def paused_parser(*args):
                entered.set()
                if not release.wait(15):
                    raise TimeoutError("Test did not release the parser")
                return original_parser(*args)

            with patch.object(worker, "parse_document", side_effect=paused_parser):
                cancellation = batch(client, auth, "default", [("cancel.txt", b"Cancellation test")])[0]
                try:
                    assert entered.wait(15)
                    payload(client.post(f"/knowledge/jobs/{cancellation['job_id']}/cancel", headers=auth))
                finally:
                    release.set()
                wait(client, auth, cancellation["job_id"], "cancelled")
            pdf = uploaded[4]["id"]
            ask = {"query": "Who should be notified and when?", "document_id": pdf,
                   "knowledge_base_ids": ["default", base_id]}
            answer = payload(client.post("/rag/query", headers=auth, json=ask))
            assert answer["citations"][0]["page"] == 1 and answer["citations"][0]["document_id"] == pdf
            payload(client.post("/rag/query", headers=auth, json={**ask, "knowledge_base_ids": [base_id]}), 404)
            path = f"/knowledge/documents/{first['id']}"
            payload(client.patch(path, headers=auth, json={"display_name": "Current", "tags": ["sla"]}))
            listed = payload(client.get("/knowledge/documents", headers=auth,
                                        params={"base_id": base_id, "tag": "sla", "search": "current"}))["documents"]
            assert listed[0]["id"] == first["id"]
            assert client.get(path + "/download", headers=auth).content == text
            assert payload(client.get(path + "/preview", headers=auth))["passages"][0]["text"].encode() == text
            task = payload(client.post(path + "/reindex", headers=auth), 202)
            wait(client, auth, task["job_id"])
            assert len(payload(client.get(path + "/preview", headers=auth))["passages"]) == 1
            payload(client.patch(path, headers=auth, json={"base_id": "default"}))
            moved = payload(client.get(path, headers=auth))
            assert moved["base_id"] == "default"
            payload(client.post("/rag/query", headers=auth, json={
                **ask, "document_id": first["id"], "knowledge_base_ids": [base_id],
            }), 404)
            both = payload(client.post("/rag/query", headers=auth, json={
                **ask, "document_id": None,
            }))
            assert both["passages_checked"] >= 2
            payload(client.delete(path, headers=auth))
            payload(client.post("/rag/query", headers=auth, json={**ask, "document_id": first["id"]}), 404)
            payload(client.delete(f"/knowledge/bases/{base_id}", headers=auth))
            payload(client.get(f"/knowledge/documents/{second['id']}", headers=auth), 404)

        with catalog(Path(directory) / "users/1") as db:
            pending = enqueue(db, "default", "restart.txt", b"Survives a restart.")
            db.execute("UPDATE jobs SET status='indexing' WHERE id=?", (pending["job_id"],))
        with TestClient(app) as restarted:
            wait(restarted, auth, pending["job_id"])
            assert payload(restarted.get(f"/knowledge/documents/{pending['id']}", headers=auth))["chunks"] == 1
    print("Knowledge checks passed: migration, formats, batch/concurrency, scoping, versions, lifecycle, retry, restart and PDF citations.")


if __name__ == "__main__":
    run()
