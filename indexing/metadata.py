"""
Metadata filtering — filter retrieval results by label or score.

In production retrieval systems, pure vector search is rarely enough.
Users want to filter by category, date, price range, etc.

Two strategies:

  Pre-filter:  filter the index before search
               - fewer candidates, faster search, lower recall
               - requires separate indexes per category (expensive)

  Post-filter: search full index, then filter results
               - simple to implement, correct recall
               - requires fetching more than K results to have K after filtering
               - what we implement here (standard for small-medium scale)

At large scale (100M+ vectors), pre-filtering via a separate index
per category or a hybrid FAISS + metadata store (e.g. Qdrant, Weaviate)
is the production solution.
"""

from pathlib import Path

from indexing.retrieval import RetrievalResult
from utils.logger import get_logger

log = get_logger(__name__)


def filter_by_label(
    results: list[RetrievalResult],
    allowed_labels: set[str],
) -> list[RetrievalResult]:
    """
    Keep only results whose directory name matches allowed_labels.

    allowed_labels: e.g. {"dog", "cat"} — matches the CIFAR-10 class
    directory names under data/raw/.

    Re-ranks filtered results from 1 to maintain consistent rank field.
    """
    filtered = [r for r in results if Path(r.image_path).parent.name in allowed_labels]

    # re-rank so rank is always 1-based and contiguous after filtering
    for new_rank, result in enumerate(filtered, start=1):
        result.rank = new_rank

    log.info(
        "metadata filter applied",
        extra={
            "original_count": len(results),
            "filtered_count": len(filtered),
            "allowed_labels": sorted(allowed_labels),
        },
    )

    return filtered


def filter_by_score(
    results: list[RetrievalResult],
    min_score: float = 0.0,
    max_score: float = 1.0,
) -> list[RetrievalResult]:
    """
    Keep only results whose cosine similarity score is within [min_score, max_score].

    Useful for:
      min_score=0.7 - only strong matches
      max_score=0.99 - exclude near-duplicates (deduplication use case)
    """
    filtered = [r for r in results if min_score <= r.score <= max_score]
    for new_rank, result in enumerate(filtered, start=1):
        result.rank = new_rank
    return filtered


def apply_filters(
    results: list[RetrievalResult],
    allowed_labels: set[str] | None = None,
    min_score: float = 0.0,
    max_score: float = 1.0,
) -> list[RetrievalResult]:
    """
    Convenience wrapper — applies all active filters in sequence.

    Called after retrieve() in the API handler when filter params
    are present in the request.
    """
    if allowed_labels:
        results = filter_by_label(results, allowed_labels)
    results = filter_by_score(results, min_score, max_score)
    return results
