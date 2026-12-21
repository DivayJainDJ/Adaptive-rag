"""Verify the default API surface and ingest all six formats without network access."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from eval.knowledge_check import batch, files, wait
from eval.offline_check import FixtureEmbeddings, create_user, headers, payload
from src import storage
from src.main import app
from src.rag import retriever_setup


def main():
    with TemporaryDirectory() as folder, patch.object(storage, "DATA_DIR", Path(folder)), patch.object(
        retriever_setup, "get_embeddings", return_value=FixtureEmbeddings(),
    ), TestClient(app) as client:
        owner = headers(create_user(client, "core.owner"))
        outsider = headers(create_user(client, "core.outsider"))
        input_files = [*files(), ("policy.txt", b"Approve expenses within 30 days.")]
        uploads = batch(client, owner, "default", input_files)
        assert len(uploads) == 6
        for upload in uploads:
            wait(client, owner, upload["job_id"])
            path = "/knowledge/documents/" + upload["id"]
            preview = payload(client.get(path + "/preview", headers=owner))
            assert preview["passages"] or preview["tables"]
            for suffix in ("", "/preview", "/download"):
                payload(client.get(path + suffix, headers=outsider), 404)
            payload(client.delete(path, headers=outsider), 404)
        assert payload(client.get("/knowledge/documents", headers=outsider))["documents"] == []
        assert all(payload(client.delete("/knowledge/documents/" + upload["id"], headers=owner)) for upload in uploads)
        assert payload(client.get("/knowledge/documents", headers=owner))["documents"] == []
        demo = payload(client.post("/rag/demo", headers=owner))["documents"]
        assert len(demo) == 4 and all(item["added"] for item in demo)
        assert len(payload(client.get("/knowledge/documents", headers=owner))["documents"]) == 4
        for prefix in ("/graph", "/evaluation", "/rag/graph", "/rag/tables", "/rag/compare"):
            assert not any(path.startswith(prefix) for path in app.openapi()["paths"])
        payload(client.post("/rag/adaptive", headers=owner, json={"query": "Can I traverse?", "grounding": "graph"}), 422)
    print("Core checks passed: six formats, indexing, previews, deletion, demos, scoped access and route boundaries.")


if __name__ == "__main__":
    main()
