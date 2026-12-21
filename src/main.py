"""
Main FastAPI application entry point.
"""

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.routes import router
from src.api.guardrails import RequestGuard

from src.knowledge.worker import lifespan
from src.knowledge.api import router as knowledge_router

app = FastAPI(title="KnowledgeOps API", lifespan=lifespan)
app.middleware("http")(RequestGuard())


def include_routes(source, paths):
    core = APIRouter()
    core.routes.extend(route for route in source.routes if route.path in paths and (route.path != "/knowledge/bases" or "GET" in route.methods))
    app.include_router(core)


app.include_router(router)
include_routes(knowledge_router, {
    "/knowledge/bases", "/knowledge/documents", "/knowledge/documents/batch",
    "/knowledge/documents/{doc_id}", "/knowledge/documents/{doc_id}/preview", "/knowledge/documents/{doc_id}/download",
    "/knowledge/documents/{doc_id}/reindex", "/knowledge/jobs/{job_id}", "/knowledge/jobs/{job_id}/cancel",
    "/knowledge/jobs/{job_id}/retry",
})


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={
        "detail": [{"loc": error["loc"], "msg": error["msg"]} for error in exc.errors()],
    })


@app.get("/")
async def root():
    return {"message": "KnowledgeOps API is running"}


@app.get("/health")
async def health():
    return {"status": "ok"}
