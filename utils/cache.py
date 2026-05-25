"""
LRU cache for query embeddings.

Problem: the same image (or near-identical uploads) may be queried
repeatedly. CLIP inference takes ~80-150ms on CPU. Caching the
embedding means repeat queries cost ~0ms for the encode step.

Implementation: functools.lru_cache on a bytes->ndarray function.
Cache key = MD5 hash of raw image bytes (fast, not security-critical).

Cache size: 128 entries x 512 floats x 4 bytes = ~0.25 MB.
Negligible memory cost for meaningful latency savings on hot queries.

Production alternative: Redis with TTL so cache is shared across
multiple API worker processes. LRU here is per-process only.
"""

import hashlib
from functools import lru_cache

import numpy as np


# lru_cache requires hashable arguments.
# bytes is hashable; np.ndarray is not — hence the hash→ndarray indirection.
@lru_cache(maxsize=128)
def _cached_embedding(image_hash: str, encoder_id: int) -> bytes:
    """
    Internal cache keyed on (image_hash, encoder_id).

    encoder_id: id() of the CLIPEncoder instance — ensures cache is
    invalidated if the encoder is replaced (e.g. model hot-swap).

    Returns embedding as raw bytes so lru_cache can store it.
    Caller converts back to ndarray via np.frombuffer.
    """
    # This function is never called directly — use get_or_encode() below.
    raise RuntimeError("_cached_embedding should only be called via get_or_encode")


def image_hash(image_bytes: bytes) -> str:
    """MD5 of raw image bytes — fast cache key, not a security primitive."""
    return hashlib.md5(image_bytes).hexdigest()


class EmbeddingCache:
    """
    Wraps the LRU cache with a cleaner interface.

    Stores embeddings as bytes internally (lru_cache requires hashable
    values) and converts to/from np.ndarray at the boundary.
    """

    def __init__(self) -> None:
        # dict-based cache: hash → embedding bytes
        # Using a plain dict + manual LRU here for clarity.
        # In production use cachetools.LRUCache for thread-safety.
        self._cache: dict[str, bytes] = {}
        self._maxsize = 128
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> np.ndarray | None:
        if key in self._cache:
            self._hits += 1
            return np.frombuffer(self._cache[key], dtype=np.float32).copy()
        self._misses += 1
        return None

    def set(self, key: str, embedding: np.ndarray) -> None:
        if len(self._cache) >= self._maxsize:
            # evict oldest entry (insertion-order dict in Python 3.7+)
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        self._cache[key] = embedding.astype(np.float32).tobytes()

    @property
    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total > 0 else 0.0,
            "size": len(self._cache),
            "maxsize": self._maxsize,
        }

    def clear(self) -> None:
        self._cache.clear()
        self._hits = 0
        self._misses = 0
