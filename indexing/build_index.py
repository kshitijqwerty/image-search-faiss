"""
Entry point for the offline index-building step.

Run once after embedding_pipeline.py completes:
    python indexing/build_index.py

Subsequent runs overwrite the existing index file.
"""

from embeddings.embedding_pipeline import load_embeddings
from indexing.faiss_index import build_flat_index, save_index
from indexing.ann_indexes import build_hnsw_index


def main() -> None:
    embeddings, _ = load_embeddings()
    # index = build_flat_index(embeddings)
    index = build_hnsw_index(embeddings)
    save_index(index)


if __name__ == "__main__":
    main()