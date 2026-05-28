"""
All API endpoint definitions.

Each handler is intentionally thin — it delegates to the modules
built in earlier phases. The handler's only jobs are:
  1. Read the uploaded file
  2. Call the right functions
  3. Return the right schema

Business logic (embedding, search, path resolution) lives in
embeddings/ and indexing/ — not here.

Updated routes with:
  - embedding cache (skip CLIP on repeat queries)
  - metadata filtering (label + score)
  - /metrics endpoint
  - structured logging per request

"""

import io
import time
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from api.dependencies import get_encoder, get_index, get_image_paths
from api.schemas import HealthResponse, SearchResponse, SearchResult, StatsResponse
from embeddings.clip_model import CLIPEncoder
from embeddings.image_loader import build_transform
from indexing.metadata import apply_filters
from indexing.retrieval import retrieve
from utils.cache import EmbeddingCache, image_hash
from utils.config import CLIP_MODEL_NAME, EMBEDDING_DIM, TOP_K

from utils.logger import get_logger

router  = APIRouter()
log     = get_logger(__name__)
_cache  = EmbeddingCache()

router = APIRouter()

# preprocessing transform is stateless — build once at module load
_transform = build_transform()

# accepted MIME types — reject non-images before touching the encoder
_ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

# ── simple in-process metrics counters ────────────────────────────────────
_metrics: dict[str, float] = {
    "requests_total":   0,
    "requests_errors":  0,
    "latency_sum_ms":   0.0,
    "cache_hits":       0,
    "cache_misses":     0,
}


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

@router.get("/metrics", tags=["utility"])
def metrics() -> dict:
    """
    Lightweight Prometheus-style metrics endpoint.

    In production this would emit proper Prometheus format via
    prometheus-fastapi-instrumentator. Here it returns JSON for
    simplicity — the same data, easier to read in development.
    """
    total = _metrics["requests_total"]
    return {
        **_metrics,
        "error_rate":       _metrics["requests_errors"] / total if total > 0 else 0.0,
        "avg_latency_ms":   _metrics["latency_sum_ms"] / total if total > 0 else 0.0,
        "cache_stats":      _cache.stats,
    }

# /search

@router.post("/search", response_model=SearchResponse, tags=["retrieval"])
async def search(
    file:           UploadFile  = File(...),
    k:              int         = Query(default=TOP_K, ge=1, le=50),
    min_score:      float       = Query(default=0.0,   ge=0.0, le=1.0),
    max_score:      float       = Query(default=1.0,   ge=0.0, le=1.0),
    label_filter:   str | None  = Query(default=None,
                                        description="Comma-separated labels e.g. dog,cat"),
    encoder:        CLIPEncoder = Depends(get_encoder),
    index                       = Depends(get_index),
    image_paths:    list[str]   = Depends(get_image_paths),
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

    Search with optional metadata filters.

    Query params:
      k            — number of results (default 10, max 50)
      min_score    — minimum cosine similarity (default 0.0)
      max_score    — maximum cosine similarity (default 1.0)
      label_filter — comma-separated class labels to restrict results
    """
    t_start = time.perf_counter()
    _metrics["requests_total"] += 1

    # validate
    if min_score > max_score:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="min_score cannot exceed max_score"
        )

    content_type = file.content_type or ""
    if content_type and content_type not in _ALLOWED_TYPES:
        _metrics["requests_errors"] += 1
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported type '{content_type}'. Accepted: {sorted(_ALLOWED_TYPES)}",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        _metrics["requests_errors"] += 1
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file.")

    # max 10 MB — reject before attempting PIL decode
    if len(raw_bytes) > 10 * 1024 * 1024:
        _metrics["requests_errors"] += 1
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail="File exceeds 10 MB limit.")

    Image.MAX_IMAGE_PIXELS = 50_000_000
    # decode
    
    try:
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except UnidentifiedImageError or Image.DecompressionBombError:
        _metrics["requests_errors"] += 1
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Could not decode image.")

    # cache lookup
    h = image_hash(raw_bytes)
    query_vec = _cache.get(h)
    cache_hit = False

    if query_vec is not None:
        cache_hit = True
        _metrics["cache_hits"] += 1
        log.info("embedding cache hit", extra={"hash": h})
    else:
        _metrics["cache_misses"] += 1
        tensor = _transform(pil_image).unsqueeze(0)       # [1, 3, 224, 224]
        embedding = encoder.encode(tensor)                   # [1, 512]
        query_vec = embedding.squeeze(0).cpu().numpy()       # [512]
        _cache.set(h, query_vec)

    # search fetch extra results to absorb post-filter losses
    fetch_k = min(max(k * 5, 50), len(image_paths))
    raw_results = retrieve(index, query_vec, image_paths, k=fetch_k)

    # metadata filters
    allowed_labels = (
        {l.strip().lower() for l in label_filter.split(",")}
        if label_filter else None
    )
    filtered = apply_filters(raw_results, allowed_labels, min_score, max_score)

    filtered.sort(key=lambda x: x.score, reverse=True)
    filtered = filtered[:k]

    # build response
    results = [
        SearchResult(
            rank=r.rank,
            image_id=r.index,
            image_path=r.image_path,
            score=round(r.score, 4),
            label=Path(r.image_path).parent.name,
        )
        for r in filtered
    ]

    latency_ms = (time.perf_counter() - t_start) * 1000
    _metrics["latency_sum_ms"] += latency_ms

    log.info("search complete", extra={
        "query_file":   file.filename,
        "k":          k,
        "returned":   len(results),
        "latency_ms": round(latency_ms, 2),
        "cache_hit":  cache_hit,
        "filters":    {"label": label_filter, "min_score": min_score},
    })

    return SearchResponse(
        query_time_ms=round(latency_ms, 2),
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
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"image_id {image_id} out of range.")
    path = Path(image_paths[image_id])
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"File not found: {path}")
    return FileResponse(str(path), media_type="image/jpeg", filename=path.name)