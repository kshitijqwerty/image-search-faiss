"""
Dependency injection for shared ML state.

FastAPI's Depends() system calls these functions before each request
handler runs. They read from app.state (populated at startup) and
raise a clean 503 if anything is not ready.

Using Depends() instead of global variables means:
  - handlers are testable in isolation (inject mock state in tests)
  - the dependency graph is explicit and inspectable
  - FastAPI documents which endpoints require which dependencies
"""

from fastapi import HTTPException, Request, status

import faiss

from embeddings.clip_model import CLIPEncoder


def get_encoder(request: Request) -> CLIPEncoder:
    encoder = getattr(request.app.state, "encoder", None)
    if encoder is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CLIP encoder not initialised. Server may still be starting.",
        )
    return encoder


def get_index(request: Request) -> faiss.Index:
    index = getattr(request.app.state, "index", None)
    if index is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="FAISS index not loaded.",
        )
    return index


def get_image_paths(request: Request) -> list[str]:
    paths = getattr(request.app.state, "image_paths", None)
    if paths is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Image path index not loaded.",
        )
    return paths