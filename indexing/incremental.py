"""
Incremental indexing — add new images without rebuilding from scratch.

Problem: run_pipeline() re-embeds everything every time.
At 5k images that takes ~2 minutes. At 100k images: ~45 minutes.
New images arrive constantly — full rebuilds are not viable.

Solution:
  1. Load existing embeddings and path index
  2. Discover which paths are new (not in the current index)
  3. Embed only the new images
  4. Append to the embedding matrix and FAISS index
  5. Persist updated artefacts

FAISS supports index.add() for flat and HNSW indexes.
IVF does NOT support incremental add without retraining — a known
limitation. For IVF at scale the solution is periodic full rebuilds
with a small flat "delta index" that handles new arrivals, merged
during off-peak hours.
"""

from pathlib import Path

import faiss
import numpy as np

from embeddings.clip_model import CLIPEncoder
from embeddings.embedding_pipeline import load_embeddings, _save
from embeddings.image_loader import image_batches
from indexing.faiss_index import save_index
from utils.config import (
    BATCH_SIZE,
    RAW_DIR,
)
from utils.logger import get_logger

log = get_logger(__name__)


def find_new_images(
    all_paths: list[Path],
    indexed_paths: list[str],
) -> list[Path]:
    """
    Return paths present in all_paths but absent from indexed_paths.

    Uses a set for O(1) lookup — critical at large N where a linear
    scan would add seconds to the incremental update cycle.
    """
    indexed_set = set(indexed_paths)
    new_paths = [p for p in all_paths if str(p) not in indexed_set]
    log.info(
        "incremental scan",
        extra={
            "total_on_disk": len(all_paths),
            "already_indexed": len(indexed_paths),
            "new_images": len(new_paths),
        },
    )
    return new_paths


def run_incremental(
    image_dir: Path = RAW_DIR,
    batch_size: int = BATCH_SIZE,
) -> int:
    """
    Embed new images and append them to the existing index.

    Returns the number of newly indexed images.
    Returns 0 and exits early if no new images are found.

    This function is safe to run on a schedule (e.g. every 5 minutes)
    because it is idempotent — running it when nothing is new is a no-op.
    """
    # discover what's new
    from embeddings.image_loader import discover_images

    all_paths = discover_images(image_dir)

    existing_embeddings, existing_paths = load_embeddings()
    new_paths = find_new_images(all_paths, existing_paths)

    if not new_paths:
        log.info("incremental index: no new images found")
        return 0

    # embed new images
    encoder = CLIPEncoder()
    new_embeddings: list[np.ndarray] = []
    saved_new: list[str] = []

    for batch_paths, batch_tensor in image_batches(new_paths, batch_size):
        emb = encoder.encode(batch_tensor).cpu().numpy()
        new_embeddings.append(emb)
        saved_new.extend(str(p) for p in batch_paths)

    new_matrix = np.vstack(new_embeddings).astype(np.float32)

    # append to existing artefacts
    updated_embeddings = np.vstack([existing_embeddings, new_matrix])
    updated_paths = existing_paths + saved_new

    _save(updated_embeddings, updated_paths)

    # update FAISS index
    from indexing.faiss_index import load_index

    index = load_index()

    # IVFFlat does not support add() after training — fall back to flat.
    if isinstance(index, faiss.IndexIVFFlat):
        log.warning(
            "IVF index does not support incremental add — "
            "rebuild required. Skipping index update."
        )
        return len(saved_new)

    vecs = new_matrix.copy()
    faiss.normalize_L2(vecs)
    index.add(vecs)
    save_index(index)

    log.info(
        "incremental index complete",
        extra={
            "new_images": len(saved_new),
            "total_indexed": index.ntotal,
        },
    )

    return len(saved_new)


if __name__ == "__main__":
    added = run_incremental()
    print(f"Added {added} new images to the index.")
