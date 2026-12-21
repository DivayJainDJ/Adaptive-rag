"""Verify durable, workspace-scoped conversations without a model call."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from eval.offline_check import create_user, headers, payload
from src import storage
from src.api import routes
from src.main import app


def main():
    with TemporaryDirectory(prefix="knowledgeops-conversation-") as directory, patch.object(
        storage, "DATA_DIR", Path(directory),
    ), patch.object(routes, "selection", return_value={"doc": "generation-1"}) as sources, patch.object(
        routes, "run_adaptive", return_value={"route": "hybrid", "status": "answered", "content": "30 minutes [1]",
            "citations": [{"id": 1, "source": "policy.txt", "excerpt": "Notify within 30 minutes.",
                           "page": None, "document_id": "doc", "metadata": {"generation": "generation-1"}}]},
    ) as adaptive:
        with TestClient(app) as client:
            alice = headers(create_user(client, "conversation.alice"))
            bob = headers(create_user(client, "conversation.bob"))
            created = payload(client.post("/conversations", headers=alice, json={"title": "SLA policy"}), 201)
            url = f"/conversations/{created['id']}"
            payload(client.get(url), 401)
            payload(client.get(url, headers=bob), 404)
            payload(client.delete(url, headers=bob), 404)
            payload(client.post(url + "/turns", headers=bob, json={"query": "When?"}), 404)
            assert not adaptive.called
            assert payload(client.get("/conversations", headers=bob))["conversations"] == []
            payload(client.post(url + "/turns", headers=alice, json={"query": "What is the deadline?"}))
            payload(client.post(url + "/turns", headers=alice, json={"query": "How about that?",
                                                                   "use_previous_question": True}))
            assert adaptive.call_args.args[1].previous_question == "What is the deadline?"
        with TestClient(app) as client:
            saved = payload(client.get(url, headers=alice))["turns"]
            assert len(saved) == 2 and saved[0]["response"]["citations"][0]["source"] == "policy.txt"
            sources.return_value = {"doc": "generation-2"}
            changed = payload(client.get(url, headers=alice))["turns"]
            assert all(row["response"]["status"] == "source_changed" for row in changed)
            assert all(not row["response"]["citations"] for row in changed)
            payload(client.delete(url, headers=alice))
            payload(client.get(url, headers=alice), 404)
    print("Conversation checks passed: ownership, saved turns, contextual follow-up, restart, and stale-source hiding.")


if __name__ == "__main__":
    main()
