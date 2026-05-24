"""
Offline embedding pipeline.

Reads every image from disk, encodes in batches via CLIP, accumulates
normalised vectors, and writes two artefacts to models/:

    embeddings.npy   — float32 array of shape [N, 512]
    image_paths.json — ordered list of N file paths

Row i in embeddings.npy corresponds to path i in image_paths.json.
That alignment must never be broken — it is the retrieval system's
primary key.
"""

import json
import time
from pathlib import Path

import numpy as np

from embeddings.clip_model import CLIPEncoder
from embeddings.image_loader import discover_images, image_batches
from utils.config import (
    RAW_DIR,
    EMBEDDING_FILE,
    IMAGE_PATHS_FILE,
    MODELS_DIR,
    BATCH_SIZE,
)


def run_pipeline(
    image_dir: Path = RAW_DIR,
    batch_size: int = BATCH_SIZE,
) -> tuple[np.ndarray, list[str]]:
    """
    Full offline embedding pipeline.

    Returns:
        embeddings:  np.ndarray [N, 512] float32 — L2-normalised
        image_paths: list[str] of length N — parallel to embeddings rows

    The return values are also persisted to disk for use by the
    indexing pipeline without re-running embedding generation.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    encoder = CLIPEncoder()
    all_paths = discover_images(image_dir)

    all_embeddings: list[np.ndarray] = []
    saved_paths: list[str] = []

    start = time.perf_counter()

    for batch_paths, batch_tensor in image_batches(all_paths, batch_size):
        # encode returns [B, 512] normalised float32 on model device
        embeddings_batch = encoder.encode(batch_tensor)

        # .cpu() moves tensor off MPS/CUDA if needed before numpy conversion.
        # numpy() shares memory with the tensor when on CPU — no copy overhead.
        all_embeddings.append(embeddings_batch.cpu().numpy())
        saved_paths.extend(str(p) for p in batch_paths)

    elapsed = time.perf_counter() - start

    # Stack list of [B, 512] arrays into one [N, 512] array.
    embeddings = np.vstack(all_embeddings).astype(np.float32)

    _log_stats(embeddings, saved_paths, elapsed)
    _save(embeddings, saved_paths)

    return embeddings, saved_paths


def _log_stats(
    embeddings: np.ndarray,
    paths: list[str],
    elapsed: float,
) -> None:
    """
    Print embedding quality diagnostics.

    Norms should all be ≈ 1.0 after L2 normalisation.
    Any norm far from 1.0 signals a bug in the normalisation step.
    """
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"\nEmbedding pipeline complete")
    print(f"  Images processed : {len(paths)}")
    print(f"  Matrix shape     : {embeddings.shape}")  # (N, 512)
    print(f"  Dtype            : {embeddings.dtype}")  # float32
    print(f"  Norm  mean/std   : {norms.mean():.4f} / {norms.std():.6f}")
    print(f"  Time elapsed     : {elapsed:.1f}s")
    print(f"  Throughput       : {len(paths)/elapsed:.1f} images/sec")


def _save(embeddings: np.ndarray, paths: list[str]) -> None:
    """
    Persist embeddings and path index to disk.

    np.save uses the .npy binary format — fast load, no parsing overhead.
    Loading 5 000 × 512 float32 from .npy takes < 5 ms.
    At 1 M images the same format loads in ~200 ms, still acceptable for
    a startup-time load. Beyond that, memory-mapped arrays (np.load mmap_mode)
    let the OS page in only the rows actually accessed.
    """
    np.save(EMBEDDING_FILE, embeddings)
    with open(IMAGE_PATHS_FILE, "w") as f:
        json.dump(paths, f)

    size_mb = EMBEDDING_FILE.stat().st_size / 1024 / 1024
    print(f"\n  embeddings.npy   → {EMBEDDING_FILE}  ({size_mb:.1f} MB)")
    print(f"  image_paths.json → {IMAGE_PATHS_FILE}")


def load_embeddings() -> tuple[np.ndarray, list[str]]:
    """
    Load persisted embeddings and path index from disk.

    Called by the indexing pipeline and the API on startup — skips
    re-running the expensive encoder pass when artefacts already exist.

    Raises FileNotFoundError if run before the pipeline has been executed.
    """
    if not EMBEDDING_FILE.exists():
        raise FileNotFoundError(
            f"No embeddings found at {EMBEDDING_FILE}. "
            "Run embedding_pipeline.py first."
        )

    embeddings = np.load(EMBEDDING_FILE)  # [N, 512]
    with open(IMAGE_PATHS_FILE) as f:
        image_paths = json.load(f)  # list[str]

    assert len(embeddings) == len(image_paths), (
        f"Embedding count {len(embeddings)} != path count {len(image_paths)}. "
        "Artefacts are out of sync — re-run the pipeline."
    )

    print(f"Loaded {len(embeddings)} embeddings from disk")
    return embeddings, image_paths


if __name__ == "__main__":
    run_pipeline()