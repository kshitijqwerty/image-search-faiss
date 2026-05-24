"""
FastAPI application factory.

Lifespan context manager handles startup and shutdown:
  - Startup: load CLIP, FAISS index, image paths into app.state
  - Shutdown: clean up (minimal here, important in production for
    releasing GPU memory, closing DB connections, draining queues)

app.state is a SimpleNamespace attached to the FastAPI app instance.
All request handlers access shared resources through it via Depends().
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from embeddings.clip_model import CLIPEncoder
from embeddings.embedding_pipeline import load_embeddings
from indexing.faiss_index import load_index


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs at server startup (before) and shutdown (after yield).

    Everything before yield: loaded once, shared across all requests.
    Everything after yield:  teardown — release resources cleanly.

    Loading order matters:
      1. CLIP first — heaviest, most likely to OOM, fail fast if so
      2. FAISS index — fast load from binary file
      3. image_paths — fast JSON parse
    """
    print("Starting up — loading ML artefacts...")

    app.state.encoder     = CLIPEncoder()
    app.state.index       = load_index()
    _, image_paths        = load_embeddings()
    app.state.image_paths = image_paths

    print(f"Ready — {app.state.index.ntotal} vectors indexed.")

    yield   # server is live and handling requests here

    # shutdown
    # In production: flush logs, close DB pools, drain async queues.
    # del here is optional — process exits anyway — but good practice.
    del app.state.encoder
    del app.state.index
    del app.state.image_paths
    print("Shutdown complete.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Image Similarity Search",
        description="Upload an image, retrieve visually similar images via CLIP + FAISS.",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS — allow Streamlit (port 8501) to call the API (port 8000).
    # In production, replace "*" with explicit allowed origins.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router, prefix="/api/v1")

    return app


# module-level app instance — uvicorn imports this
app = create_app()