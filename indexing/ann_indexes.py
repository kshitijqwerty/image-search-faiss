"""
ANN index builders — HNSW and IVF.

Both functions follow the same interface as build_flat_index():
  input:  float32 [N, D] normalised embeddings
  output: populated faiss. Index ready for search
"""

import time

import faiss
import numpy as np

from utils.config import EMBEDDING_DIM


# HNSW
def build_hnsw_index(
    embeddings: np.ndarray,
    M:                int = 32,
    ef_construction:  int = 200,
    ef_search:        int = 128,
) -> faiss.IndexHNSWFlat:
    """
    Build an HNSW index for approximate nearest-neighbour search.

    Args:
        embeddings:      float32 [N, D] L2-normalised vectors.
        M:               number of bidirectional edges per node.
                         16-64 is the practical range.
                         M=16  - low memory, lower recall
                         M=32  - good default for recall/memory balance
                         M=64  - high recall, 2x memory of M=32
        ef_construction: size of the dynamic candidate list during index
                         build. Higher = better graph quality but slower
                         build. 100-200 is standard. Does not affect RAM
                         after build completes.
        ef_search:       candidate pool size during query. Can be changed
                         after build without rebuilding — use this as the
                         runtime recall dial.
                         ef_search must be >= k (number of results requested).

    Memory formula (approximate):
        (M x 2 x 4 bytes per node) x N
        M=32, N=1M - ~256 MB on top of the raw vector storage.

    HNSW does not require a training step — vectors are added directly.
    Build time scales as O(N x M x log N).
    """
    assert embeddings.dtype == np.float32
    assert embeddings.shape[1] == EMBEDDING_DIM

    print(f"Building HNSW index  M={M}, ef_construction={ef_construction}...")
    t0 = time.perf_counter()

    # IndexHNSWFlat stores full-precision vectors (no quantisation).
    # The IP suffix means inner product metric — correct for unit vectors.
    index = faiss.IndexHNSWFlat(EMBEDDING_DIM, M, faiss.METRIC_INNER_PRODUCT)

    # ef_construction must be set before adding vectors.
    index.hnsw.efConstruction = ef_construction

    # Fail-safe L2 normalize
    vecs = embeddings.copy()
    faiss.normalize_L2(vecs)
    index.add(vecs)

    # ef_search can be adjusted at any point after build.
    index.hnsw.efSearch = ef_search

    elapsed = time.perf_counter() - t0
    print(f"HNSW built — {index.ntotal} vectors  ({elapsed:.1f}s)")
    return index


def set_ef_search(index: faiss.IndexHNSWFlat, ef_search: int) -> None:
    """
    Adjust HNSW query recall at runtime without rebuilding.

    Higher ef_search -> more candidates evaluated -> better recall, slower query.
    Call this to trade latency for recall on a per-request basis if needed.
    """
    index.hnsw.efSearch = ef_search


# IVF
def build_ivf_index(
    embeddings: np.ndarray,
    nlist:  int | None = None,
    nprobe: int        = 8,
) -> faiss.IndexIVFFlat:
    """
    Build an IVF (Inverted File Index) for ANN search.

    Args:
        embeddings: float32 [N, D] L2-normalised vectors.
        nlist:      number of Voronoi cells (k-means clusters).
                    Rule of thumb: sqrt(N).
                    More cells -> finer partitioning -> faster search but
                    requires more training data per cell (need ~30x-50x
                    nlist training vectors for stable k-means).
                    If None, defaults to sqrt(N) clamped to [16, 4096].
        nprobe:     number of cells searched per query.
                    nprobe=1      - fastest, lowest recall
                    nprobe=nlist  - exact search (same as Flat)
                    nprobe=8-32   - good practical default

    IVF requires a training step before vectors can be added:
        1. k-means on the embeddings - nlist centroids
        2. Each vector assigned to its nearest centroid
        3. Inverted lists store vectors per cell

    Training time: O(N x D x nlist x iterations).
    """
    assert embeddings.dtype == np.float32
    assert embeddings.shape[1] == EMBEDDING_DIM

    N = len(embeddings)

    if nlist is None:
        nlist = int(np.sqrt(N))
        nlist = max(16, min(nlist, 4096))   # clamp to sane range

    # IVF needs at least 39 x nlist training points for stable k-means.
    # With fewer points FAISS will warn and produce a degraded index.
    min_train = 39 * nlist
    if N < min_train:
        print(
            f"WARNING: N={N} < recommended {min_train} training points "
            f"for nlist={nlist}. Reducing nlist to {N // 39}."
        )
        nlist = max(1, N // 39)

    print(f"Building IVF index  nlist={nlist}, nprobe={nprobe}...")
    t0 = time.perf_counter()

    vecs = embeddings.copy()
    faiss.normalize_L2(vecs)

    # Quantiser defines how to measure distance between a vector and a centroid.
    # IndexFlatIP as quantiser - exact centroid distance (inner product).
    quantiser = faiss.IndexFlatIP(EMBEDDING_DIM)
    index     = faiss.IndexIVFFlat(quantiser, EMBEDDING_DIM, nlist, faiss.METRIC_INNER_PRODUCT)

    # Training: k-means to find nlist centroids.
    # Must call train() before add().
    assert not index.is_trained
    index.train(vecs)
    assert index.is_trained

    index.add(vecs)
    index.nprobe = nprobe   # cells searched per query — tunable at runtime

    elapsed = time.perf_counter() - t0
    print(f"IVF built — {index.ntotal} vectors, {nlist} cells  ({elapsed:.1f}s)")
    return index


def set_nprobe(index: faiss.IndexIVFFlat, nprobe: int) -> None:
    """
    Adjust IVF query recall at runtime without rebuilding.
    Equivalent role to set_ef_search() for HNSW.
    """
    index.nprobe = nprobe