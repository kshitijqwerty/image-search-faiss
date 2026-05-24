from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent.parent
DATA_DIR  = BASE_DIR / "data"
RAW_DIR   = DATA_DIR / "raw"
MODELS_DIR = BASE_DIR / "models"

# ── CLIP model ─────────────────────────────────────────────────────────────
# ViT-B-32: Vision Transformer with 32×32 patches. Good accuracy/speed
# tradeoff on CPU. Produces 512-d embeddings.
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "openai"
EMBEDDING_DIM   = 512

# ── Storage ────────────────────────────────────────────────────────────────
EMBEDDING_FILE   = MODELS_DIR / "embeddings.npy"
IMAGE_PATHS_FILE = MODELS_DIR / "image_paths.json"
FAISS_INDEX_FILE = MODELS_DIR / "faiss.index"

# ── Preprocessing ──────────────────────────────────────────────────────────
# 224 is CLIP's expected input resolution — do not change this.
IMAGE_SIZE = 224

# Larger batch = higher RAM usage but better throughput.
# 64 is safe for 8 GB RAM. Increase to 128 on 16 GB.
BATCH_SIZE = 64

# Retrieval 
TOP_K = 10