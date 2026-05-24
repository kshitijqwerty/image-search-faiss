"""
All API endpoint definitions.

Each handler is intentionally thin — it delegates to the modules
built in earlier phases. The handler's only jobs are:
  1. Read the uploaded file
  2. Call the right functions
  3. Return the right schema

Business logic (embedding, search, path resolution) lives in
embeddings/ and indexing/ — not here.

"""

import io
import time
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from api.dependencies import get_encoder, get_index, get_image_paths
from api.schemas import HealthResponse, SearchResponse, SearchResult, StatsResponse
from embeddings.clip_model import CLIPEncoder
from embeddings.image_loader import build_transform
from indexing.retrieval import retrieve
from utils.config import CLIP_MODEL_NAME, EMBEDDING_DIM, TOP_K

router = APIRouter()

# preprocessing transform is stateless — build once at module load
_transform = build_transform()

# accepted MIME types — reject non-images before touching the encoder
_ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


# /health

@router.get("/health", response_model=HealthResponse, tags=["utility"])
def health(
    index       = Depends(get_index),
) -> HealthResponse:
    """
    Liveness check. Load balancers and k8s probes hit this endpoint.
    Returns 200 when the model and index are ready to serve requests.
    Returns 503 (via dependency) when still loading.
    """
    return HealthResponse(
        status="ok",
        index_size=index.ntotal,
        model=CLIP_MODEL_NAME,
        index_type=type(index).__name__,
    )


# /stats

@router.get("/stats", response_model=StatsResponse, tags=["utility"])
def stats(
    index       = Depends(get_index),
    image_paths = Depends(get_image_paths),
) -> StatsResponse:
    """System statistics — useful for monitoring dashboards."""
    return StatsResponse(
        total_images=len(image_paths),
        embedding_dim=EMBEDDING_DIM,
        index_type=type(index).__name__,
        top_k_default=TOP_K,
    )


# /search

@router.post("/search", response_model=SearchResponse, tags=["retrieval"])
async def search(
    file:        UploadFile = File(..., description="Query image (JPEG/PNG/WebP)"),
    k:           int        = TOP_K,
    encoder:     CLIPEncoder = Depends(get_encoder),
    index                    = Depends(get_index),
    image_paths: list[str]   = Depends(get_image_paths),
) -> SearchResponse:
    """
    Upload a query image, retrieve the top-K most similar images.

    Steps:
      1. Validate file type and read bytes
      2. Decode to PIL, apply CLIP preprocessing
      3. Encode with CLIP -> 512-d normalised vector
      4. FAISS ANN search -> top-K indices + scores
      5. Resolve indices to file paths and labels
      6. Return structured JSON

    k: number of results (default from config, max 50).
    """
    t_start = time.perf_counter()

    # 1. validate and read
    content_type = file.content_type or ""
    if content_type and content_type not in _ALLOWED_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{file.content_type}'. "
                   f"Accepted: {sorted(_ALLOWED_TYPES)}",
        )

    k = max(1, min(k, 50))   # clamp — never allow unbounded searches

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    # 2. decode and preprocess
    try:
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode image. File may be corrupt.",
        )

    tensor = _transform(pil_image)              # [3, 224, 224]
    batch  = tensor.unsqueeze(0)                # [1, 3, 224, 224]

    # 3. encode
    embedding = encoder.encode(batch)           # [1, 512] normalised
    query_vec = embedding.squeeze(0).cpu().numpy()  # [512] float32

    # 4. search
    raw_results = retrieve(index, query_vec, image_paths, k=k)

    # 5. build response
    results = [
        SearchResult(
            rank=r.rank,
            image_id=r.index,
            image_path=r.image_path,
            score=round(r.score, 4),
            label=Path(r.image_path).parent.name,
        )
        for r in raw_results
    ]

    query_time_ms = (time.perf_counter() - t_start) * 1000

    return SearchResponse(
        query_time_ms=round(query_time_ms, 2),
        results=results,
    )


# /image/{image_id}

@router.get("/image/{image_id}", tags=["retrieval"])
def get_image(
    image_id:    int,
    image_paths: list[str] = Depends(get_image_paths),
):
    """
    Serve an image file by its integer ID (row index in embedding matrix).

    Used by the Streamlit frontend to display retrieved images without
    needing direct filesystem access. In production this would redirect
    to a signed S3/GCS URL instead of reading from local disk.
    """
    if image_id < 0 or image_id >= len(image_paths):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"image_id {image_id} out of range [0, {len(image_paths)-1}].",
        )

    path = Path(image_paths[image_id])
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Image file not found on disk: {path}",
        )

    return FileResponse(
        path=str(path),
        media_type="image/jpeg",
        filename=path.name,
    )