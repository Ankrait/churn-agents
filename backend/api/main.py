"""Точка входа FastAPI: маршруты, CORS, жизненный цикл, обработка ошибок."""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api.routes import (
    admin,
    auth,
    datasets,
    eval as eval_routes,
    health,
    hitl,
    predict,
    tasks,
)
from backend.core.config import get_settings
from backend.core.exceptions import MFLException
from backend.db.session import dispose_db, init_db
from backend.services.ensemble import EnsembleError
from backend.services.inference import InferenceError
from backend.services.pipeline import PipelineError
from backend.services.seed import ensure_seed_data
from backend.utils.ids import new_id
from backend.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging()
    await init_db()
    if settings.auto_bootstrap and settings.env in {"local", "dev", "test"}:
        try:
            await ensure_seed_data()
        except Exception as exc:  # noqa: BLE001 — старт не должен падать из-за seed
            logger.warning("seed_failed: %s", exc)
    logger.info("app_started", extra={"extra_fields": {"env": settings.env, "provider": settings.llm_provider}})
    try:
        yield
    finally:
        await dispose_db()
        logger.info("app_stopped")


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title=settings.project_name,
        version=settings.version,
        description=(
            "Мультиагентный прогноз оттока клиентов: агенты DataAnalyst → ModelSelector → "
            "Validator → Critic → Editor, гибридный RAG (BM25 + векторный поиск + RRF), "
            "HITL и активное обучение."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID") or new_id("req")
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "request_failed",
                extra={"extra_fields": {"path": request.url.path, "request_id": request_id}},
            )
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
        logger.info(
            "request",
            extra={
                "extra_fields": {
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "ms": round(elapsed_ms, 1),
                    "request_id": request_id,
                }
            },
        )
        return response

    @application.exception_handler(MFLException)
    async def mfl_exception_handler(request: Request, exc: MFLException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @application.exception_handler(PipelineError)
    @application.exception_handler(InferenceError)
    @application.exception_handler(EnsembleError)
    async def domain_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"error": "invalid_request", "message": str(exc)})

    @application.get("/", include_in_schema=False)
    async def root() -> dict[str, Any]:
        return {
            "name": settings.project_name,
            "version": settings.version,
            "docs": "/docs",
            "health": "/health",
        }

    application.include_router(health.router)
    application.include_router(auth.router)
    application.include_router(datasets.router)
    application.include_router(predict.router)
    application.include_router(tasks.router)
    application.include_router(hitl.router)
    application.include_router(admin.router)
    application.include_router(eval_routes.router)
    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "backend.api.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
