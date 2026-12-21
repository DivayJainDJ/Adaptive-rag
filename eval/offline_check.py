"""Check authentication and private workspace workflows offline."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src import storage
from src.llms import local
from src.main import app
from src.rag import document_answers, retriever_setup

PASSWORD = "offline-fixture-password"


class FixtureEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class FixtureModel:
    model = "offline-fixture"

    def invoke(self, prompt):
        assert prompt == "What is RAG?"
        return AIMessage(content="Retrieval-augmented generation.")

    def with_structured_output(self, schema, **kwargs):
        def answer(prompt):
            content = prompt.to_string()
            assert "T-101" not in content and "tickets.csv" not in content
            if "lunch stipend" in content:
                return schema(answer="", citation_ids=[])
            if "simulate malformed response" in content:
                raise OutputParserException("fixture")
            if "simulate invalid citation" in content:
                return schema(answer="Invalid source", citation_ids=[42])
            assert "30 minutes" in content
            return schema(answer="Notify the on-call manager within 30 minutes.", citation_ids=[1])

        return RunnableLambda(answer)


def payload(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


def create_user(client: TestClient, username: str) -> str:
    credentials = {"username": username, "password": PASSWORD}
    payload(client.post("/auth/register", json=credentials), 201)
    return payload(client.post("/auth/login", json=credentials))["access_token"]


def headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def verify_application(client: TestClient) -> None:
    payload(client.get("/knowledge/documents"), 401)
    payload(client.post("/rag/demo"), 401)
    invalid = client.post("/auth/register", json={"username": "invalid", "password": "hide-me"})
    assert invalid.status_code == 422 and "hide-me" not in invalid.text
    first = create_user(client, "first.user")
    second = create_user(client, "second.user")
    first_headers, second_headers = headers(first), headers(second)
    payload(client.post("/auth/register", json={"username": "FIRST.USER", "password": PASSWORD}), 409)
    payload(client.post("/auth/login", json={"username": "first.user", "password": "wrong-password"}), 401)
    assert payload(client.get("/auth/me", headers=first_headers))["username"] == "first.user"
    payload(client.get("/auth/me", headers=headers("x" * 43)), 401)

    demo = payload(client.post("/rag/demo", headers=first_headers))
    duplicate = payload(client.post("/rag/demo", headers=first_headers))
    assert all(item["added"] for item in demo["documents"])
    assert all(not item["added"] for item in duplicate["documents"])
    catalog = payload(client.get("/knowledge/documents", headers=first_headers))["documents"]
    docs = {item["name"]: item["id"] for item in catalog}
    assert docs.keys() == {"sla-policy.txt", "sla-policy-prior.txt", "vendor-register.txt", "tickets.csv"}
    assert not payload(client.get("/knowledge/documents", headers=second_headers))["documents"]
    question = {"query": "Who should handle an SLA breach?", "document_id": docs["sla-policy.txt"]}
    answer = payload(client.post("/rag/query", headers=first_headers, json=question))
    assert answer["status"] == "answered" and answer["passages_checked"] == 1
    assert answer["citations"][0]["source"] == "sla-policy.txt"
    payload(client.post("/rag/query", headers=second_headers, json=question), 404)
    unsupported = payload(client.post("/rag/query", headers=first_headers, json={
        **question, "query": "What is the lunch stipend?",
    }))
    assert unsupported["status"] == "no_support" and not unsupported["citations"]
    assert unsupported["retrieved_passages"][0]["source"] == "sla-policy.txt"
    for query in ("simulate malformed response", "simulate invalid citation"):
        invalid_answer = payload(client.post("/rag/query", headers=first_headers, json={**question, "query": query}))
        assert invalid_answer["status"] == "invalid_answer" and not invalid_answer["citations"]
    empty = payload(client.post("/rag/query", headers=second_headers, json={"query": question["query"]}))
    assert empty["status"] == "no_documents" and empty["passages_checked"] == 0
    with storage.database(storage.DATA_DIR / "accounts.sqlite3") as connection:
        users = connection.execute("SELECT salt, password_hash FROM users ORDER BY id").fetchall()
        assert users[0]["salt"] != users[1]["salt"] and users[0]["password_hash"] != users[1]["password_hash"]
        stored_tokens = {row[0] for row in connection.execute("SELECT token_hash FROM sessions")}
        assert first not in stored_tokens and second not in stored_tokens
        assert all(re.fullmatch("[a-f0-9]{64}", token) for token in stored_tokens)
        connection.execute("UPDATE sessions SET expires_at = 0 WHERE user_id = 2")
    payload(client.get("/auth/me", headers=second_headers), 401)
    payload(client.post("/auth/logout", headers=first_headers))
    payload(client.get("/knowledge/documents", headers=first_headers), 401)


def main() -> None:
    with TemporaryDirectory(prefix="knowledgeops-offline-") as directory, patch.object(
        storage, "DATA_DIR", Path(directory),
    ), patch.object(retriever_setup, "get_embeddings", return_value=FixtureEmbeddings()), patch.object(
        document_answers, "get_local_llm", return_value=FixtureModel(),
    ), patch.object(
        local, "get_local_llm", return_value=FixtureModel(),
    ), patch("socket.socket.connect", side_effect=AssertionError("Offline check attempted a network connection")):
        with TestClient(app) as client:
            verify_application(client)
    print("Offline checks passed: sign-in, account isolation, grounded answers and session invalidation.")


if __name__ == "__main__":
    main()
