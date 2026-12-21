"""Bound request rates and emit content-free operational logs for the local API."""

import json
import logging
from collections import OrderedDict
from time import monotonic, perf_counter

from fastapi.responses import JSONResponse

log = logging.getLogger("uvicorn.error")
WINDOW = 60
LIMITS = {"authentication": 40, "writes": 90, "reads": 600}
MAX_CLIENTS = 2048


class RequestGuard:
    def __init__(self):
        self.buckets = OrderedDict()

    async def __call__(self, request, call_next):
        group = ("authentication" if request.url.path in {"/auth/login", "/auth/register", "/auth/browser-session"}
                 else "reads" if request.method in {"GET", "HEAD", "OPTIONS"} else "writes")
        client = request.client.host if request.client else "unknown"
        key = client, group
        now = monotonic()
        started, count = self.buckets.pop(key, (now, 0))
        if now - started >= WINDOW:
            started, count = now, 0
        if len(self.buckets) >= MAX_CLIENTS:
            self.buckets.popitem(last=False)
        self.buckets[key] = (started, count + 1)
        before = perf_counter()
        if count >= LIMITS[group]:
            response = JSONResponse({"detail": "Too many requests. Try again shortly."}, status_code=429,
                                    headers={"Retry-After": str(max(1, int(WINDOW - (now - started)) + 1))})
        else:
            length = request.headers.get("content-length")
            if length and length.isascii() and length.isdecimal() and (len(length) > 10 or int(length) > 161 * 1024 * 1024):
                response = JSONResponse({"detail": "Request exceeds the upload limit."}, status_code=413)
            else:
                response = await call_next(request)
        log.info("%s", json.dumps({"event": "knowledgeops_request",
            "group": group, "method": request.method, "status": response.status_code,
            "duration_ms": round((perf_counter() - before) * 1000, 1),
        }, separators=(",", ":")))
        return response
