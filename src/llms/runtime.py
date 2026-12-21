"""Deadline, admission and failure tracking for the local inference process."""

import asyncio
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock
from time import monotonic

import httpx

ORIGIN = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
RECOVERY_SECONDS = 2.0
_admission = Lock()
_retry_at = 0.0


class LocalModelError(ConnectionError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass
class RequestBudget:
    deadline: float
    failure: str | None = None
    attempts: int = 0
    recovery_wait_ms: float = 0.0


_request: ContextVar[RequestBudget | None] = ContextVar("local_model_budget", default=None)


@contextmanager
def model_request(seconds):
    existing = _request.get()
    if existing is not None:
        yield existing
        return
    budget = RequestBudget(monotonic() + seconds)
    token = _request.set(budget)
    try:
        yield budget
    finally:
        _request.reset(token)


def remaining_seconds():
    budget = _request.get()
    return max(0, budget.deadline - monotonic()) if budget else float("inf")


def failure_code():
    budget = _request.get()
    return budget.failure if budget else None


def _error(code):
    budget = _request.get()
    if budget and budget.failure is None:
        budget.failure = code
    return LocalModelError(code)


def ensure_model_time():
    if code := failure_code():
        raise LocalModelError(code)
    if remaining_seconds() < 1:
        raise _error("deadline_exceeded")


async def _post(payload, timeout):
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=min(timeout, 2.0)),
                                 trust_env=False, follow_redirects=False) as client:
        response = await client.post(f"{ORIGIN}/api/chat", json=payload)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
            raise ValueError("Invalid Ollama response")
        return data


async def local_inference(payload, timeout):
    """Admit one request, cancel its transport at the wall deadline, and never queue."""
    global _retry_at
    budget = _request.get()
    if budget and budget.failure:
        raise LocalModelError(budget.failure)
    duration = min(timeout, remaining_seconds())
    if duration <= 0:
        raise _error("deadline_exceeded")
    if not _admission.acquire(blocking=False):
        raise _error("model_busy")
    try:
        call_deadline = monotonic() + duration
        wait = _retry_at - monotonic()
        if wait > 0:
            if wait + .10 >= duration:
                raise _error("model_recovering")
            await asyncio.sleep(wait)
            if budget:
                budget.recovery_wait_ms += wait * 1000
            duration = min(remaining_seconds(), call_deadline - monotonic())
            if duration <= 0:
                raise _error("deadline_exceeded")
        if budget:
            budget.attempts += 1
        try:
            return await asyncio.wait_for(_post(payload, duration), duration)
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            _retry_at = monotonic() + RECOVERY_SECONDS
            raise _error("model_timeout") from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            code = "model_missing" if status == 404 else "model_busy" if status in {429, 503} else "model_http_error"
            if code != "model_missing":
                _retry_at = monotonic() + RECOVERY_SECONDS
            raise _error(code) from exc
        except httpx.HTTPError as exc:
            _retry_at = monotonic() + RECOVERY_SECONDS
            raise _error("model_unreachable") from exc
        except ValueError as exc:
            raise _error("model_protocol_error") from exc
    finally:
        _admission.release()
