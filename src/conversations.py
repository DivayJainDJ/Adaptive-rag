"""Bounded adaptive conversations stored inside each account's workspace."""

import json
from contextlib import contextmanager
from collections import Counter
from uuid import uuid4

from src.storage import database

MAX_CONVERSATIONS = 50
MAX_TURNS = 40


@contextmanager
def history_db(library):
    with database(library / "conversations.sqlite3") as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                question TEXT NOT NULL,
                response TEXT NOT NULL
            );
        """)
        db.execute("""CREATE TABLE IF NOT EXISTS answer_feedback (
            turn_id INTEGER PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE,
            verdict TEXT NOT NULL, note TEXT NOT NULL DEFAULT ''
        )""")
        with db:
            yield db


def list_threads(db):
    return [dict(row) for row in db.execute("SELECT id, title FROM conversations ORDER BY rowid DESC")]


def create_thread(db, title):
    db.execute("BEGIN IMMEDIATE")
    if db.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] >= MAX_CONVERSATIONS:
        raise ValueError("Delete an old conversation to start a new one.")
    key = uuid4().hex
    db.execute("INSERT INTO conversations VALUES (?, ?)", (key, title))
    return {"id": key, "title": title}


def find_thread(db, key):
    row = db.execute("SELECT id, title FROM conversations WHERE id = ?", (key,)).fetchone()
    if row is None:
        raise LookupError("Conversation not found.")
    return dict(row)


def recent_turns(db, key):
    return [{"id": row["id"], "question": row["question"], "response": public_response(row),
             "feedback": {"verdict": row["verdict"], "note": row["note"]} if row["verdict"] else None} for row in reversed(
        db.execute("SELECT t.id,t.question,t.response,f.verdict,f.note FROM turns t LEFT JOIN answer_feedback f ON f.turn_id=t.id WHERE t.conversation_id = ? ORDER BY t.id DESC LIMIT ?",
                   (key, MAX_TURNS)).fetchall()
    )]


def public_response(row):
    response = json.loads(row["response"])
    response.pop("request", None)
    return response


def find_turn(db, key, turn_id):
    return db.execute("SELECT * FROM turns WHERE conversation_id=? AND id=?", (key, turn_id)).fetchone()


def save_turn(db, key, question, result, request=None):
    db.execute("BEGIN IMMEDIATE")
    find_thread(db, key)
    citations = result["citations"]
    # Tool results may depend on private data that is not represented by document citations.
    if result["route"] in {"csv", "relationship", "compare"}:
        content = "Tool result was shown during the original request. Run the tool again to see current data."
        citations = []
    else:
        content = result["content"]
    public_citations = [{
        "id": cite["id"], "source": cite["source"], "page": cite["page"], "excerpt": cite["excerpt"],
        **({"source_type": "web", "url": cite["url"], "published": cite.get("published")}
           if cite.get("source_type") == "web" else
           {"document_id": cite["document_id"], "generation": cite["metadata"].get("generation", "legacy"),
            "metadata": {key: cite["metadata"][key] for key in
                         ("table_id", "row", "sheet", "table_method", "extraction_method", "source_url", "captured_at") if key in cite["metadata"]}}),
    } for cite in citations]
    record = {"content": content, "citations": public_citations, "status": result["status"],
              "route": result["route"], "reliability": result.get("reliability"), "request": request,
              "timings": result.get("timings", []), "rewrites": result.get("rewrites", []),
              "model_calls": result.get("model_calls"), "infrastructure_error": result.get("infrastructure_error"),
              "usage": result.get("usage"), "total_ms": sum(node["ms"] for node in result.get("timings", []))}
    db.execute("INSERT INTO turns (conversation_id, question, response) VALUES (?, ?, ?)",
               (key, question, json.dumps(record)))
    db.execute("""DELETE FROM turns WHERE conversation_id = ? AND id NOT IN
                  (SELECT id FROM turns WHERE conversation_id = ? ORDER BY id DESC LIMIT ?)""",
               (key, key, MAX_TURNS))


def analytics(db):
    routes, outcomes, failures = Counter(), Counter(), Counter()
    observed = []
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "observed_calls": 0}
    for row in db.execute("SELECT response FROM turns"):
        response = json.loads(row["response"])
        routes[response.get("route") or "unknown"] += 1
        outcomes[response.get("status") or "unknown"] += 1
        if response.get("infrastructure_error"):
            failures[response["infrastructure_error"]] += 1
        if response.get("timings") and isinstance(response.get("total_ms"), (float, int)):
            observed.append(response["total_ms"])
        if usage := response.get("usage"):
            for key in tokens:
                tokens[key] += usage[key]
    return {"turns": sum(routes.values()), "routes": routes, "outcomes": outcomes, "failures": failures,
            "timed_turns": len(observed), "mean_node_ms": sum(observed) / len(observed) if observed else None,
            "tokens": tokens if tokens["observed_calls"] else None}


def readable_turns(turns, generations):
    for turn in turns:
        response = turn["response"]
        if any(generations.get(cite["document_id"]) != cite["generation"] for cite in response["citations"]
               if cite.get("source_type") != "web"):
            turn["response"] = {**response, "status": "source_changed", "citations": [], "rewrites": [],
                                "reliability": {"status": "source_changed"},
                                "content": "A source for this answer changed or was removed. Ask again for a current answer."}
    return turns
