"""
Benchmarks all three index types — Flat, HNSW, IVF — across:
  - Query latency (ms)
  - Recall@10 vs ground truth from Flat index
  - Memory footprint (MB)

Run from project root:
    python indexing/benchmark.py
"""

import time
from dataclasses import dataclass

import faiss
import numpy as np

from embeddings.embedding_pipeline import load_embeddings
from indexing.faiss_index import build_flat_index
from indexing.ann_indexes import build_hnsw_index, build_ivf_index

N_QUERIES   = 100    # queries to average latency over
K           = 10     # neighbours to retrieve per query
WARMUP_RUNS = 5      # discarded runs to prime CPU caches


@dataclass
class BenchmarkResult:
    name:       str
    latency_ms: float    # mean query latency
    recall:     float    # recall@K vs flat ground truth
    memory_mb:  float    # index RAM footprint


def ground_truth(flat_index: faiss.IndexFlatIP, queries: np.ndarray, k: int) -> np.ndarray:
    """
    Exact top-K indices from the flat index.
    Used as ground truth to measure ANN recall.
    """
    _, indices = flat_index.search(queries, k)
    return indices   # [Q, K]


def measure_recall(ann_indices: np.ndarray, exact_indices: np.ndarray) -> float:
    """
    Recall@K = fraction of exact top-K neighbours found by ANN.

    For each query, count how many of the ANN results appear in the
    exact results, averaged across all queries.

    recall@10 = 0.95 means on average 9.5 of the true top-10 are returned.
    """
    total, found = 0, 0
    for ann_row, exact_row in zip(ann_indices, exact_indices):
        # filter out -1 padding (can appear in IVF with low nprobe)
        ann_set   = set(ann_row[ann_row != -1])
        exact_set = set(exact_row[exact_row != -1])
        found += len(ann_set & exact_set)
        total += len(exact_set)
    return found / total if total > 0 else 0.0


def measure_latency(index: faiss.Index, queries: np.ndarray, k: int) -> float:
    """
    Average query latency in milliseconds over N_QUERIES queries.
    Warmup runs are discarded to avoid cold-cache bias.
    """
    # warmup
    for q in queries[:WARMUP_RUNS]:
        index.search(q.reshape(1, -1), k)

    t0 = time.perf_counter()
    for q in queries:
        index.search(q.reshape(1, -1), k)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    return elapsed_ms / len(queries)


def index_memory_mb(index: faiss.Index) -> float:
    """
    Estimate index memory by creating a temp file index.
    """
    import tempfile, os
    with tempfile.NamedTemporaryFile(delete=False, suffix=".index") as f:
        tmp_path = f.name
    try:
        faiss.write_index(index, tmp_path)
        return os.path.getsize(tmp_path) / 1024 / 1024
    finally:
        os.unlink(tmp_path)


def run_benchmark() -> None:
    embeddings, _ = load_embeddings()

    # held-out query set — use last N_QUERIES embeddings, not in the index
    # for a fair test. Here we reuse index vectors since N=5000 is small,
    # but in production queries would be unseen vectors.
    rng     = np.random.default_rng(seed=0)
    q_idx   = rng.choice(len(embeddings), size=N_QUERIES, replace=False)
    queries = embeddings[q_idx].copy()   # [100, 512] float32

    # build all indexes
    flat_index = build_flat_index(embeddings)
    hnsw_index = build_hnsw_index(embeddings, M=32, ef_construction=200, ef_search=128)
    ivf_index  = build_ivf_index(embeddings, nprobe=8)

    # ground truth from exact flat index
    exact_indices = ground_truth(flat_index, queries, K)

    # benchmark each index
    results: list[BenchmarkResult] = []

    for name, index in [
        ("IndexFlatIP",   flat_index),
        ("IndexHNSWFlat", hnsw_index),
        ("IndexIVFFlat",  ivf_index),
    ]:
        _, ann_indices = index.search(queries, K)   # [Q, K]
        recall  = measure_recall(ann_indices, exact_indices)
        latency = measure_latency(index, queries, K)
        memory  = index_memory_mb(index)

        results.append(BenchmarkResult(
            name=name,
            latency_ms=latency,
            recall=recall,
            memory_mb=memory,
        ))

    _print_results(results)
    _nprobe_sweep(ivf_index, queries, exact_indices)
    _ef_search_sweep(hnsw_index, queries, exact_indices)


def _print_results(results: list[BenchmarkResult]) -> None:
    print(f"\n{'='*60}")
    print(f"{'Index':<20} {'Latency (ms)':>14} {'Recall@10':>12} {'Memory (MB)':>12}")
    print(f"{'-'*60}")
    for r in results:
        print(
            f"{r.name:<20} {r.latency_ms:>13.3f}  "
            f"{r.recall:>11.3f}  {r.memory_mb:>11.1f}"
        )
    print(f"{'='*60}")


def _nprobe_sweep(
    index:         faiss.IndexIVFFlat,
    queries:       np.ndarray,
    exact_indices: np.ndarray,
) -> None:
    """
    Sweep nprobe from 1 -> nlist and print recall + latency at each step.
    Shows the recall/latency tradeoff curve for IVF.
    """
    nlist  = index.nlist
    probes = sorted(set([1, 2, 4, 8, 16, 32, nlist]))

    print(f"\nIVF nprobe sweep  (nlist={nlist})")
    print(f"{'nprobe':>8} {'Latency (ms)':>14} {'Recall@10':>12}")
    print("-" * 36)

    for nprobe in probes:
        if nprobe > nlist:
            continue
        index.nprobe = nprobe
        _, ann_idx   = index.search(queries, K)
        recall       = measure_recall(ann_idx, exact_indices)
        latency      = measure_latency(index, queries, K)
        print(f"{nprobe:>8}  {latency:>13.3f}  {recall:>11.3f}")


def _ef_search_sweep(
    index:         faiss.IndexHNSWFlat,
    queries:       np.ndarray,
    exact_indices: np.ndarray,
) -> None:
    """
    Sweep ef_search and print recall + latency at each step.
    Shows the recall/latency tradeoff curve for HNSW.
    """
    ef_values = [16, 32, 64, 128, 256, 512]

    print(f"\nHNSW ef_search sweep")
    print(f"{'ef_search':>10} {'Latency (ms)':>14} {'Recall@10':>12}")
    print("-" * 38)

    for ef in ef_values:
        index.hnsw.efSearch = ef
        _, ann_idx          = index.search(queries, K)
        recall              = measure_recall(ann_idx, exact_indices)
        latency             = measure_latency(index, queries, K)
        print(f"{ef:>10}  {latency:>13.3f}  {recall:>11.3f}")


if __name__ == "__main__":
    run_benchmark()