"""
app/application.py – FastAPI application factory.

The ``create_app()`` factory is the single entry-point for building the
FastAPI application instance.  It wires together:

- Logging initialisation
- Application metadata
- Startup / shutdown lifecycle hooks
- Router registration
- Global exception handler
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from loguru import logger

from app.core.config import settings
from app.core.logging import setup_logging
from app.services.candidate_loader import get_candidates


# ---------------------------------------------------------------------------
# Lifespan (replaces deprecated on_event startup/shutdown)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan context manager.

    On startup:
        - Initialise logging.
        - Eagerly load and cache the candidate dataset so the first
          POST /rank call doesn't pay the load penalty.

    On shutdown:
        - Log graceful shutdown.
    """
    # --- Startup ---
    setup_logging()
    logger.info("=" * 60)
    logger.info("Starting {} v{}", settings.app_name, settings.app_version)
    logger.info("Candidates file: {}", settings.candidates_path)
    logger.info("=" * 60)

    try:
        candidates = get_candidates()
        logger.info(
            "Startup complete | {} candidates ready.", len(candidates)
        )
    except FileNotFoundError as exc:
        logger.error("Startup warning – could not pre-load candidates: {}", exc)
        # We don't abort startup; the /rank endpoint will surface the error.
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected error during candidate pre-load: {}", exc)

    yield  # hand control to FastAPI

    # --- Shutdown ---
    logger.info("Shutting down {} – goodbye.", settings.app_name)


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """
    Build and return the configured FastAPI application instance.

    Returns
    -------
    FastAPI
        Ready-to-serve application.
    """
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Intelligent Candidate Discovery & Ranking API.\n\n"
            "Reads a job description, evaluates candidates across six scoring "
            "dimensions, and returns a ranked list with explainable results."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Register routers
    # ------------------------------------------------------------------
    from app.api.routes import router  # local import to avoid circular deps

    app.include_router(router)

    # ------------------------------------------------------------------
    # Global exception handler – never crash with an unformatted 500
    # ------------------------------------------------------------------
    @app.exception_handler(Exception)
    async def global_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception(
            "Unhandled exception on {} {}: {}",
            request.method,
            request.url.path,
            exc,
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error. Check server logs for details.",
                "path": str(request.url.path),
            },
        )

    logger.debug("FastAPI application created successfully.")
    return app
