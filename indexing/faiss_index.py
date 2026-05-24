"""
FAISS index lifecycle — build, persist, load, search.

This module only deals with vectors and integer indices.
It has no knowledge of images, paths, or CLIP — those
concerns live in retrieval.py and the embedding pipeline.
"""

import time
from pathlib import Path

import faiss
import numpy as np

from utils.config import (
    EMBEDDING_DIM,
    FAISS_INDEX_FILE,
    TOP_K,
)


def build_flat_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build an exact inner-product index from a float32 embedding matrix.

    IndexFlatIP stores every vector verbatim and computes exact dot
    products at query time. No training step required — vectors are
    added directly.

    Args:
        embeddings: float32 array [N, D], L2-normalised.

    Returns:
        Populated FAISS index ready for search.

    On unit vectors: inner product == cosine similarity.
    Higher score == more similar. Range: [-1.0, 1.0].
    """
    assert embeddings.dtype == np.float32, (
        f"FAISS requires float32, got {embeddings.dtype}"
    )
    assert embeddings.shape[1] == EMBEDDING_DIM, (
        f"Expected dim {EMBEDDING_DIM}, got {embeddings.shape[1]}"
    )

    index = faiss.IndexFlatIP(EMBEDDING_DIM)

    # faiss.normalize_L2 is an in-place operation.
    # Embeddings are already normalised from the pipeline, but
    # re-normalising here is a cheap safety net — idempotent on
    # unit vectors (norm of 1.0 divided by 1.0 = no change).
    vecs = embeddings.copy()
    faiss.normalize_L2(vecs)

    index.add(vecs)

    print(f"Built IndexFlatIP — {index.ntotal} vectors, dim {EMBEDDING_DIM}")
    return index


def save_index(index: faiss.Index, path: Path = FAISS_INDEX_FILE) -> None:
    """
    Persist a FAISS index to disk in FAISS binary format.

    faiss.write_index serialises the entire index — vectors + metadata —
    into a single file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))
    size_mb = path.stat().st_size / 1024 / 1024
    print(f"Index saved → {path}  ({size_mb:.1f} MB)")


def load_index(path: Path = FAISS_INDEX_FILE) -> faiss.Index:
    """
    Load a persisted FAISS index from disk.

    Works for any index type — Flat, IVF, HNSW — the binary format
    encodes the index type and all parameters.

    Raises FileNotFoundError if the index has not been built yet.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No FAISS index at {path}. "
            "Run indexing/build_index.py first."
        )
    index = faiss.read_index(str(path))
    print(f"Loaded index — {index.ntotal} vectors, type: {type(index).__name__}")
    return index


def search(
    index: faiss.Index,
    query: np.ndarray,
    k: int = TOP_K,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the k nearest neighbours for one or more query vectors.

    Args:
        index: any populated FAISS index.
        query: float32 array of shape [D] or [Q, D].
               Single vector [D] is reshaped to [1, D] internally.
        k:     number of neighbours to return per query.

    Returns:
        scores:  float32 [Q, k] — inner product scores, descending.
        indices: int64   [Q, k] — row indices into the embedding matrix.
                 -1 means FAISS could not find k neighbours (only possible
                 with IVF/HNSW when nprobe or ef_search is too low).

    Query vector must be L2-normalised before calling this function.
    Un-normalised queries produce meaningless score comparisons.
    """
    if query.ndim == 1:
        query = query.reshape(1, -1)        # [D] → [1, D]

    assert query.dtype == np.float32, (
        f"Query must be float32, got {query.dtype}"
    )

    # Re-normalise the query as a safety net — same rationale as in build.
    q = query.copy()
    faiss.normalize_L2(q)

    t0 = time.perf_counter()
    scores, indices = index.search(q, k)    # both shape [Q, k]
    latency_ms = (time.perf_counter() - t0) * 1000

    print(f"Search latency: {latency_ms:.2f} ms  (k={k}, Q={len(q)})")
    return scores, indices