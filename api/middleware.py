"""
Request middleware — runs on every HTTP request before the handler.

Responsibilities:
  1. Assign a unique request_id to every request
  2. Log request start and end with latency
  3. Attach request_id to response headers for tracing

In production this request_id propagates to every downstream service
call (database, cache, other APIs) so you can trace a single user
request across the entire system in your log aggregator.
"""

import time
import uuid

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from utils.logger import get_logger

log = get_logger("middleware")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Logs every request with method, path, status code, and latency.
    Attaches X-Request-ID header to every response.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = str(uuid.uuid4())[:8]   # short 8-char ID is readable

        # make request_id available to handlers via request.state
        request.state.request_id = request_id

        t_start = time.perf_counter()

        log.info(
            "request started",
            extra={
                "request_id": request_id,
                "method":     request.method,
                "path":       request.url.path,
            },
        )

        response = await call_next(request)

        latency_ms = (time.perf_counter() - t_start) * 1000

        log.info(
            "request complete",
            extra={
                "request_id": request_id,
                "method":     request.method,
                "path":       request.url.path,
                "status":     response.status_code,
                "latency_ms": round(latency_ms, 2),
            },
        )

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Latency-Ms"] = f"{latency_ms:.2f}"

        return response