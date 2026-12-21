"""Exercise hard deadlines, admission and recovery without stalling actual Ollama."""

import asyncio
from time import perf_counter
from unittest.mock import patch

import httpx

from src.llms import runtime


async def exercise():
    cancelled = asyncio.Event()
    started = asyncio.Event()
    release = asyncio.Event()
    payload = {"model": "local"}
    sent = []

    async def stalled(data, timeout):
        sent.append(data)
        started.set()
        try:
            await release.wait()
        finally:
            cancelled.set()

    async def expect(data, timeout, code):
        try:
            await runtime.local_inference(data, timeout)
        except runtime.LocalModelError as exc:
            assert exc.code == code, exc.code
        else:
            raise AssertionError(code)

    async def first():
        with runtime.model_request(.09) as request:
            await expect(payload, 1, "model_timeout")
            await expect(payload, 1, "model_timeout")
            assert request.attempts == 1

    with patch.object(runtime, "_post", side_effect=stalled), patch.object(runtime, "RECOVERY_SECONDS", .06):
        start = perf_counter()
        concurrent = asyncio.create_task(first())
        await started.wait()
        with runtime.model_request(1) as other:
            await expect(payload, .2, "model_busy")
            assert other.attempts == 0
        await concurrent
        assert perf_counter() - start < .5 and cancelled.is_set()
        assert len(sent) == 1
        with runtime.model_request(.03):
            await expect(payload, .03, "model_recovering")
        assert len(sent) == 1

    async def healthy(data, timeout):
        return {"message": {"content": "ready"}}

    with patch.object(runtime, "_post", side_effect=healthy):
        with runtime.model_request(.2) as fresh:
            assert (await runtime.local_inference(payload, 1))["message"]["content"] == "ready"
            assert fresh.failure is None and fresh.attempts == 1
            assert fresh.recovery_wait_ms > 0
        with runtime.model_request(0):
            await expect(payload, 1, "deadline_exceeded")
    async def refused(data, timeout):
        raise httpx.ConnectError("refused")
    with patch.object(runtime, "_post", side_effect=refused):
        with runtime.model_request(1):
            await expect(payload, 1, "model_unreachable")


if __name__ == "__main__":
    asyncio.run(exercise())
    print("Admission, hard deadline, cancellation, no same-request retry, cooldown and recovery passed.")
