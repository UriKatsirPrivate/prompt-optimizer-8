"""FastAPI layer over the PromptOptimizer pipeline.

The optimizer is built lazily inside the lifespan (never at import time), so
importing this module requires no API key; tests inject a ready-made
optimizer into create_app() instead.
"""

import asyncio
import json
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.llm import LLM, LLMError
from app.models import (
    ChatReply,
    ChatRequest,
    ClarifyRequest,
    ClarifyResponse,
    OptimizeRequest,
    OptimizeResponse,
    TestPromptRequest,
    TestPromptResponse,
)
from app.pipeline import PromptOptimizer

STATIC_DIR = Path(__file__).parent / "static"

_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)


class _SlidingWindowRateLimiter:
    """Per-IP sliding window rate limiter (60 s window).

    TODO(security): This in-memory limiter is per Cloud Run instance. For
    multi-instance deployments under public traffic (ALLOW_UNAUTHENTICATED=true),
    pair it with Cloud Armor or a shared Redis store.
    """

    def __init__(self, max_requests_per_minute: int) -> None:
        self._limit = max_requests_per_minute
        self._hits: dict[str, deque[float]] = {}
        self._max_keys = 10_000

    def check(self, key: str) -> bool:
        if self._limit <= 0:
            return True
        now = time.monotonic()
        cutoff = now - 60.0
        bucket = self._hits.get(key)
        if bucket is None:
            if len(self._hits) >= self._max_keys:
                self._hits.clear()
            bucket = deque()
            self._hits[key] = bucket
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self._limit:
            return False
        bucket.append(now)
        return True


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client else "unknown"


def create_app(optimizer: PromptOptimizer | None = None) -> FastAPI:
    initial_rpm = (
        optimizer.settings.rate_limit_rpm
        if optimizer is not None
        else get_settings().rate_limit_rpm
    )
    limiter = _SlidingWindowRateLimiter(initial_rpm)

    async def enforce_rate_limit(request: Request) -> None:
        # TODO(security): Public tool intentionally deployed unauthenticated
        # (ALLOW_UNAUTHENTICATED=true in deploy/deploy.env); enforce per-IP
        # rate limiting on all LLM-backed POST routes.
        if not limiter.check(_client_ip(request)):
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait a minute before trying again.",
            )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if optimizer is not None:
            app.state.optimizer = optimizer
            app.state.model = optimizer.settings.model
        else:
            settings = get_settings()
            llm = LLM(
                model=settings.model,
                max_concurrency=settings.max_concurrency,
            )
            app.state.optimizer = PromptOptimizer(llm, settings)
            app.state.model = settings.model
        yield

    app = FastAPI(
        title="Prompt Optimizer",
        description=(
            "Multi-agent prompt optimization service built on the eight "
            "techniques from the talk 'How LLMs Actually Work — Prompting "
            "from First Principles': a use-case analyzer, eight parallel "
            "technique judges, a prompt writer, and a critic."
        ),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", _CSP_HEADER)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Referrer-Policy", "strict-origin-when-cross-origin"
        )
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        if request.method == "POST":
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.post(
        "/clarify",
        response_model=ClarifyResponse,
        dependencies=[Depends(enforce_rate_limit)],
    )
    async def clarify(req: ClarifyRequest) -> ClarifyResponse:
        try:
            return await app.state.optimizer.clarify(req)
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post(
        "/optimize",
        response_model=OptimizeResponse,
        dependencies=[Depends(enforce_rate_limit)],
    )
    async def optimize(req: OptimizeRequest) -> OptimizeResponse:
        try:
            return await app.state.optimizer.optimize(req)
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post(
        "/optimize/stream",
        dependencies=[Depends(enforce_rate_limit)],
    )
    async def optimize_stream(req: OptimizeRequest) -> StreamingResponse:
        """NDJSON stream: one progress event per line, then a final
        {"event": "result"} (or {"event": "error"}) line."""
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=32)

        async def progress(event: dict[str, Any]) -> None:
            await queue.put(event)

        async def run() -> None:
            try:
                result = await app.state.optimizer.optimize(req, progress=progress)
                await queue.put({"event": "result", "data": result.model_dump()})
            except LLMError as exc:
                await queue.put({"event": "error", "detail": str(exc)})
            except Exception as exc:
                await queue.put({"event": "error", "detail": f"internal error: {exc}"})
            finally:
                await queue.put(None)

        async def lines() -> AsyncIterator[str]:
            task = asyncio.create_task(run())
            try:
                while (event := await queue.get()) is not None:
                    yield json.dumps(event) + "\n"
                await task
            finally:
                task.cancel()

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.post(
        "/chat",
        response_model=ChatReply,
        dependencies=[Depends(enforce_rate_limit)],
    )
    async def chat(req: ChatRequest) -> ChatReply:
        try:
            return await app.state.optimizer.chat(req)
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post(
        "/test-prompt",
        response_model=TestPromptResponse,
        dependencies=[Depends(enforce_rate_limit)],
    )
    async def test_prompt(req: TestPromptRequest) -> TestPromptResponse:
        try:
            return await app.state.optimizer.test_prompt(req)
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "model": app.state.model}

    # /healthz is a reserved path on *.run.app — Cloud Run's frontend intercepts
    # it and returns its own 404 — but keep it for non-Cloud-Run deployments.
    app.get("/healthz", include_in_schema=False)(health)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


app = create_app()
