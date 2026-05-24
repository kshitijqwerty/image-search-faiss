"""
Translates raw FAISS output (integer indices + scores) into
structured results the API and frontend can consume.

FAISS knows nothing about images — it returns row numbers.
This module is the bridge between the vector world and the file world.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from indexing.faiss_index import search
from utils.config import TOP_K


@dataclass
class RetrievalResult:
    """
    Single retrieved image with its similarity score.

    rank:       1-based position in results (1 = most similar).
    image_path: absolute path to the image file on disk.
    score:      cosine similarity in [-1.0, 1.0].
                >0.9  - nearly identical
                >0.7  - same semantic category, likely
                <0.4  - weak or coincidental similarity
    index:      row index in the embedding matrix (useful for debugging).
    """

    rank: int
    image_path: str
    score: float
    index: int


def retrieve(
    index,
    query_embedding: np.ndarray,
    image_paths: list[str],
    k: int = TOP_K,
) -> list[RetrievalResult]:
    """
    Run a nearest-neighbour search and return structured results.

    Args:
        index:           populated FAISS index.
        query_embedding: [512] float32, L2-normalised query vector.
        image_paths:     ordered list where position i → image file for vector i.
        k:               number of results to return.

    Returns:
        List of RetrievalResult sorted by descending similarity score.
        Results with FAISS index == -1 are silently filtered out
        (can occur with IVF/HNSW indexes under low nprobe/ef_search).
    """
    scores, indices = search(index, query_embedding, k=k)

    # scores and indices are [1, k] because we passed a single query.
    # Squeeze to [k] for easier iteration.
    scores = scores[0]
    indices = indices[0]

    results: list[RetrievalResult] = []
    for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
        if idx == -1:
            # FAISS could not fill k results — skip gracefully.
            continue
        results.append(
            RetrievalResult(
                rank=rank,
                image_path=image_paths[idx],
                score=float(score),
                index=int(idx),
            )
        )

    return results


def print_results(results: list[RetrievalResult]) -> None:
    """
    Pretty-print retrieval results to stdout.
    Useful for notebook and CLI debugging.
    """
    print(f"\n{'Rank':<6} {'Score':<8} {'Class':<12} {'Filename'}")
    print("-" * 55)
    for r in results:
        class_name = Path(r.image_path).parent.name
        filename = Path(r.image_path).name
        print(f"{r.rank:<6} {r.score:<8.4f} {class_name:<12} {filename}")
