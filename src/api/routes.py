"""Authentication, private conversations, and adaptive answers."""

from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field, StringConstraints

from src.auth import BROWSER_COOKIE, Session, browser_login, login, logout, register, require_session
from src import conversations
from src.knowledge.catalog import selection
from src.rag.adaptive import AdaptiveRequest, run as run_adaptive
from src.rag.document_answers import document_answer
from src.rag.document_upload import upload_document
from src.rag.retrieval import Options
from src.storage import user_library

router = APIRouter()
SignedIn = Annotated[Session, Depends(require_session)]
DEMO_DATA = Path(__file__).resolve().parents[2] / "demo" / "data"


Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
DocumentID = Annotated[str, StringConstraints(min_length=1, max_length=150)]


class ChatQuestion(BaseModel):
    query: Question
    mode: Literal["documents", "csv"] = "documents"
    table_id: str | None = Field(default=None, max_length=150)
    document_id: DocumentID | None = None
    knowledge_base_ids: list[DocumentID] | None = Field(default=None, max_length=30)
    retrieval: Options = Field(default_factory=Options)
    verify: bool = False


@router.get("/workspace/settings")
def workspace_settings(session: SignedIn):
    from src.llms.local import get_local_llm
    from src.rag.retrieval import DEFAULT_RERANKER
    import os
    return {"provider": "Ollama (local)", "model": get_local_llm().model,
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "reranker": os.getenv("RERANKER_MODEL") or DEFAULT_RERANKER,
            "provider_api_charge": 0, "currency": None, "infrastructure_cost": None,
            "configuration": "server_environment"}


router.add_api_route("/auth/register", register, methods=["POST"], status_code=201)
router.add_api_route("/auth/login", login, methods=["POST"])
router.add_api_route("/auth/browser-session", browser_login, methods=["POST"])


@router.get("/auth/me")
def current_user(session: SignedIn):
    return {"username": session.username}


@router.post("/auth/logout")
def sign_out(session: SignedIn, response: Response):
    response.delete_cookie(BROWSER_COOKIE, path="/api")
    return logout(session)


def require_core_request(request: AdaptiveRequest):
    if request.grounding in {"graph", "hybrid"} or any(
        (request.graph_source, request.graph_target, request.compare_ids, request.table_id)
    ):
        raise HTTPException(422, "Choose Automatic, Documents, or Web.")


@router.post("/rag/adaptive")
def adaptive(request: AdaptiveRequest, session: SignedIn):
    """Choose a bounded route and return its evidence and operational trace."""
    require_core_request(request)
    return run_adaptive(user_library(session.user_id), request)


class ConversationCreate(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class ConversationQuestion(AdaptiveRequest):
    use_previous_question: bool = False


@router.get("/conversations")
def conversation_list(session: SignedIn):
    with conversations.history_db(user_library(session.user_id)) as db:
        return {"conversations": conversations.list_threads(db)}


@router.post("/conversations", status_code=201)
def conversation_create(request: ConversationCreate, session: SignedIn):
    with conversations.history_db(user_library(session.user_id)) as db:
        try:
            return conversations.create_thread(db, request.title)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc


@router.get("/conversations/{key}")
def conversation_read(key: DocumentID, session: SignedIn):
    library = user_library(session.user_id)
    with conversations.history_db(library) as db:
        thread = require_conversation(db, key)
        turns = conversations.recent_turns(db, key)
    return {**thread, "turns": conversations.readable_turns(turns, selection(library))}


@router.delete("/conversations/{key}")
def conversation_delete(key: DocumentID, session: SignedIn):
    with conversations.history_db(user_library(session.user_id)) as db:
        if not db.execute("DELETE FROM conversations WHERE id = ?", (key,)).rowcount:
            raise HTTPException(404, "Conversation not found.")
    return {"deleted": True}


def require_conversation(db, key):
    try:
        return conversations.find_thread(db, key)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/conversations/{key}/turns")
def conversation_ask(key: DocumentID, request: ConversationQuestion, session: SignedIn):
    require_core_request(request)
    library = user_library(session.user_id)
    with conversations.history_db(library) as db:
        require_conversation(db, key)
        previous = db.execute(
            "SELECT question FROM turns WHERE conversation_id = ? ORDER BY id DESC LIMIT 1", (key,),
        ).fetchone() if request.use_previous_question else None
    if previous and request.previous_question is None:
        request = request.model_copy(update={"previous_question": previous["question"]})
    result = run_adaptive(library, request)
    with conversations.history_db(library) as db:
        try:
            conversations.save_turn(db, key, request.query, result, request.model_dump(exclude_unset=True) | {"use_previous_question": False})
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
    return result


@router.post("/rag/query")
def ask(request: ChatQuestion, session: SignedIn):
    library = user_library(session.user_id)
    try:
        if request.mode == "csv":
            raise HTTPException(422, "Use document chat for indexed CSV files.")
        options = request.retrieval.model_copy(deep=True)
        if request.knowledge_base_ids is not None:
            scoped = options.filters.knowledge_base_ids
            options.filters.knowledge_base_ids = [
                key for key in request.knowledge_base_ids if scoped is None or key in scoped
            ]
        return document_answer(library, request.query, request.document_id, options, verify=request.verify)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/rag/demo")
def load_demo(session: SignedIn):
    library = user_library(session.user_id)
    documents = []
    for name in ("sla-policy.txt", "sla-policy-prior.txt", "vendor-register.txt", "tickets.csv"):
        documents.append(upload_document(library, name, (DEMO_DATA / name).read_bytes()))
    return {"documents": documents}
