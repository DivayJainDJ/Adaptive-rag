"""Connect the workspace to the local Ollama server."""

import asyncio
import os
from functools import lru_cache

from fastapi import HTTPException
from httpx import HTTPError
from langchain_ollama import ChatOllama
from ollama import RequestError, ResponseError
from ollama._types import ChatRequest

from src.llms.runtime import ORIGIN, LocalModelError, local_inference, model_request


class BoundedChatOllama(ChatOllama):
    """Reuse LangChain's prompt/schema handling with a cancellable local transport."""

    wall_timeout: float = 20.0

    async def _request_chat(self, messages, stop, kwargs):
        parameters = self._chat_params(messages, stop, **kwargs)
        # The graph already aggregates a complete result before answering.
        parameters["stream"] = False
        payload = ChatRequest(**parameters).model_dump(mode="json", exclude_none=True)
        return await local_inference(payload, self.wall_timeout)

    def _create_chat_stream(self, messages, stop=None, **kwargs):
        yield asyncio.run(self._request_chat(messages, stop, kwargs))

    async def _acreate_chat_stream(self, messages, stop=None, **kwargs):
        yield await self._request_chat(messages, stop, kwargs)


@lru_cache(maxsize=2)
def get_local_llm(timeout: int = 60):
    return BoundedChatOllama(
        model=os.getenv("OLLAMA_MODEL") or "qwen2.5:3b",
        base_url=ORIGIN,
        temperature=0,
        wall_timeout=timeout,
        client_kwargs={"timeout": timeout},
    )


def chat(question: str) -> str:
    model = get_local_llm()
    if "cloud" in model.model.casefold():
        raise HTTPException(503, "Select an installed local Ollama model.")
    try:
        with model_request(24):
            return model.invoke(question).text()
    except LocalModelError as exc:
        raise HTTPException(503, {"message": "The local model cannot serve this request.", "code": exc.code}) from exc
    except (ConnectionError, HTTPError, RequestError, ResponseError) as exc:
        raise HTTPException(503, "Start Ollama and check that your model is installed.") from exc
