"""
FastAPI application factory.

Lifespan context manager handles startup and shutdown:
  - Startup: load CLIP, FAISS index, image paths into app.state
  - Shutdown: clean up (minimal here, important in production for
    releasing GPU memory, closing DB connections, draining queues)

app.state is a SimpleNamespace attached to the FastAPI app instance.
All request handlers access shared resources through it via Depends().

Updated app factory with:
  - RequestLoggingMiddleware
  - Model warmup on startup (eliminates cold-start latency on first request)
"""

from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.middleware import RequestLoggingMiddleware
from api.routes import router
from embeddings.clip_model import CLIPEncoder
from embeddings.embedding_pipeline import load_embeddings
from indexing.faiss_index import load_index
from utils.config import CLIP_MODEL_NAME
from utils.logger import get_logger

log = get_logger(__name__)


def _warmup(encoder: CLIPEncoder) -> None:
    """
    Run one dummy forward pass through CLIP immediately after loading.

    PyTorch JIT and CPU threading pools are initialised lazily — the
    first real inference call pays a 200-500ms cold-start penalty.
    Warmup absorbs that cost at startup so the first user request
    sees normal latency.
    """
    log.info("running model warmup pass...")
    dummy = torch.zeros(1, 3, 224, 224)
    encoder.encode(dummy)
    log.info("warmup complete")


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("server starting up")

    app.state.encoder     = CLIPEncoder()
    _warmup(app.state.encoder)

    app.state.index       = load_index()
    _, image_paths        = load_embeddings()
    app.state.image_paths = image_paths

    log.info("startup complete", extra={
        "index_size": app.state.index.ntotal,
        "model":      CLIP_MODEL_NAME,
        "index_type": type(app.state.index).__name__,
    })

    yield

    log.info("server shutting down")
    del app.state.encoder
    del app.state.index
    del app.state.image_paths
    print("Shutdown complete.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Image Similarity Search",
        version="0.1.0",
        lifespan=lifespan,
    )

    # middleware executes in reverse registration order.
    # CORSMiddleware must be outermost — register it last.
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router, prefix="/api/v1")
    return app


app = create_app()