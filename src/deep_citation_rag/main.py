
import logging
import time

from fastapi import FastAPI, Request

from deep_citation_rag.api.routes import router
from deep_citation_rag.core.config import settings
from deep_citation_rag.observability.logging_config import configure_logging


# Initialize logging before application startup.
configure_logging()

logger = logging.getLogger(__name__)


app = FastAPI(
    title="Deep Citation RAG API",
    description=(
        "A Retrieval-Augmented Generation system with "
        "precise document-level citations."
    ),
    version="1.0.0",
)


app.include_router(router)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """
    Log incoming HTTP requests and their processing time.
    """

    start_time = time.perf_counter()

    method = request.method
    path = request.url.path

    try:
        response = await call_next(request)

        duration = time.perf_counter() - start_time

        logger.info(
            "HTTP request | method=%s | path=%s | status=%s | duration=%.4fs",
            method,
            path,
            response.status_code,
            duration
        )

        return response

    except Exception:
        duration = time.perf_counter() - start_time

        logger.exception(
            "HTTP request failed | method=%s | path=%s | duration=%.4fs",
            method,
            path,
            duration
        )

        raise


@app.get("/")
def root():
    """Return basic application information."""

    return {
        "application": "Deep Citation RAG",
        "version": "1.0.0",
        "message": "Welcome to the Deep Citation RAG API.",
        "documentation": "/docs",
    }


@app.get("/health")
def health():
    """Return API health information."""

    return {
        "status": "healthy",
        "application": settings.APP_ENV,
    }
