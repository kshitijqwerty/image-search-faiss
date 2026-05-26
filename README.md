# Image Similarity Search

A production-style image similarity search engine built with CLIP, FAISS, FastAPI, and Streamlit. Upload any image and retrieve the most semantically similar images from an indexed dataset using approximate nearest-neighbour vector search.

---

## What it does

```
query image
    → CLIP ViT-B-32 encodes it to a 512-d L2-normalised vector
    → FAISS ANN index finds top-K nearest vectors
    → integer indices resolve to image paths
    → results returned with cosine similarity scores
```

---

## Tech stack

| Component | Library | Purpose |
|---|---|---|
| Embedding | `open-clip-torch` | CLIP ViT-B-32, 512-d image embeddings |
| Vector search | `faiss-cpu` / `faiss-gpu` | exact and ANN nearest-neighbour search |
| API | `fastapi` + `uvicorn` | REST inference server |
| Frontend | `streamlit` | upload UI and results grid |
| ML framework | `torch` + `torchvision` | preprocessing and inference |
| Data | `numpy` + `pillow` | embedding storage and image loading |

---

## Project structure

```
image-similarity-search/
│
├── embeddings/
│   ├── __init__.py
│   ├── clip_model.py          # CLIPEncoder — loads ViT-B-32, encode()
│   ├── image_loader.py        # discover, preprocess, batch images
│   └── embedding_pipeline.py  # offline: embed all images, save to disk
│
├── indexing/
│   ├── __init__.py
│   ├── faiss_index.py         # build/save/load/search FAISS flat index
│   ├── ann_indexes.py         # HNSW and IVF index builders
│   ├── retrieval.py           # resolve FAISS results → RetrievalResult
│   ├── benchmark.py           # latency + recall benchmark across index types
│   ├── incremental.py         # append new images without full rebuild
│   └── metadata.py            # post-filter by label and score range
│
├── api/
│   ├── __init__.py
│   ├── app.py                 # FastAPI factory, lifespan, middleware
│   ├── routes.py              # /search /health /stats /metrics /image/{id}
│   ├── schemas.py             # Pydantic request/response models
│   ├── dependencies.py        # shared state accessors via Depends()
│   └── middleware.py          # request ID, latency logging
│
├── frontend/
│   ├── __init__.py
│   ├── app.py                 # Streamlit entry point
│   ├── api_client.py          # HTTP client for FastAPI backend
│   └── components.py          # reusable UI rendering functions
│
├── utils/
│   ├── __init__.py
│   ├── config.py              # single source of truth for all constants
│   ├── logger.py              # structured JSON logging
│   ├── cache.py               # LRU embedding cache
│   └── download_dataset.py    # CIFAR-10 download and disk export
│
├── data/
│   ├── raw/                   # JPEG images organised by class label
│   │   ├── airplane/
│   │   ├── automobile/
│   │   └── ...
│   └── .gitkeep
│
├── models/                    # generated artefacts — gitignored
│   ├── embeddings.npy         # float32 [N, 512] L2-normalised
│   ├── image_paths.json       # ordered path list — position i = vector i
│   └── faiss.index            # serialised FAISS index
│
├── notebooks/
│   ├── visualise_embeddings.ipynb   # UMAP projection + NN sanity check
│   ├── test_retrieval.ipynb         # query by image, visualise results
│   └── benchmark_viz.ipynb          # recall vs latency curves
│
├── tests/
│   └── test_api.py            # API smoke tests
│
├── main.py                    # uvicorn entry point
├── requirements-torch.txt     # PyTorch — CPU or GPU, install first
├── requirements.txt           # all other dependencies
├── .gitignore
└── README.md
```

---

## Setup

### 1. Clone and create environment

```bash
git clone <repo-url>
cd image-similarity-search

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
```

### 2. Install PyTorch

Install PyTorch first using the correct index URL for your hardware. Open
`requirements-torch.txt` and uncomment the block that matches your setup,
then run:

```bash
pip install -r requirements-torch.txt
```

**CPU (default — ~200 MB, works everywhere):**
```text
--index-url https://download.pytorch.org/whl/cpu
torch
torchvision
```

**GPU / CUDA (~2 GB — uncomment the GPU block in requirements-torch.txt):**
```text
--index-url https://download.pytorch.org/whl/cu121
torch
torchvision
```

CUDA version guide — match the URL to your driver (`nvidia-smi` shows max supported version):

| CUDA version | Index URL |
|---|---|
| 11.8 | `https://download.pytorch.org/whl/cu118` |
| 12.1 | `https://download.pytorch.org/whl/cu121` |
| 12.4 | `https://download.pytorch.org/whl/cu124` |

Verify GPU is detected after install:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### 3. Install remaining dependencies

```bash
pip install -r requirements.txt
```

> **GPU note:** `requirements.txt` uses `faiss-cpu` by default. If running on
> GPU, replace it with `faiss-gpu` before installing.

### 4. Download dataset

```bash
python utils/download_dataset.py
```

Downloads CIFAR-10 and saves 5 000 images to `data/raw/` organised by class
label. Writes `models/image_paths.json` as the ID-to-path mapping.

### 5. Generate embeddings

```bash
python embeddings/embedding_pipeline.py
```

Encodes all images with CLIP ViT-B-32 in batches of 64. Saves
`models/embeddings.npy` (float32 [N, 512], L2-normalised) and updates
`models/image_paths.json`.

Expected output:
```
Images processed : 5000
Matrix shape     : (5000, 512)
Norm mean/std    : 1.0000 / 0.000003
Throughput       : ~38 images/sec (CPU) · ~400 images/sec (GPU)
```

### 6. Build FAISS index

```bash
python indexing/build_index.py
```

Builds an `IndexHNSWFlat` (M=32, ef_search=128) by default. Saves
`models/faiss.index`.

### 7. Run the API server

```bash
python main.py
```

Server starts on `http://localhost:8000`. Interactive docs at
`http://localhost:8000/docs`.

### 8. Run the frontend

```bash
# in a second terminal
streamlit run frontend/app.py
```

Opens at `http://localhost:8501`.

---

## Hardware requirements

| Setup | Minimum RAM | Embedding throughput | Search latency (5k) |
|---|---|---|---|
| CPU | 8 GB | ~38 img/sec | ~0.3 ms |
| GPU (CUDA) | 8 GB RAM + 4 GB VRAM | ~400 img/sec | ~0.1 ms |
| Apple Silicon (MPS) | 8 GB unified | ~120 img/sec | ~0.2 ms |

Device priority in `clip_model.py`: CUDA → MPS → CPU. No code changes needed
when switching hardware — the encoder detects and uses the best available device
automatically.

---

## API reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | liveness check — index size, model, index type |
| `GET` | `/api/v1/stats` | total images, embedding dim, default K |
| `GET` | `/api/v1/metrics` | request count, error rate, avg latency, cache stats |
| `POST` | `/api/v1/search` | upload image, retrieve top-K similar images |
| `GET` | `/api/v1/image/{id}` | serve image file by integer ID |

### `POST /api/v1/search` — query parameters

| Param | Type | Default | Description |
|---|---|---|---|
| `k` | int | 10 | number of results (max 50) |
| `min_score` | float | 0.0 | minimum cosine similarity |
| `max_score` | float | 1.0 | maximum cosine similarity |
| `label_filter` | string | null | comma-separated class labels e.g. `dog,cat` |

```bash
# basic search — find any dog image first
IMG=$(find data/raw/dog -name "*.jpg" | head -1)

# basic search
curl -X POST http://localhost:8000/api/v1/search \
     -F "file=@${IMG}" | python -m json.tool

# filter to dogs only, strong matches only
curl -X POST "http://localhost:8000/api/v1/search?k=10&label_filter=dog&min_score=0.7" \
     -F "file=@${IMG}" | python -m json.tool

# health check
curl http://localhost:8000/api/v1/health | python -m json.tool

# metrics
curl http://localhost:8000/api/v1/metrics | python -m json.tool
```

### Response schema

```json
{
  "query_time_ms": 142.3,
  "results": [
    {
      "rank": 1,
      "image_id": 412,
      "image_path": "data/raw/dog/00412.jpg",
      "score": 0.9341,
      "label": "dog"
    }
  ]
}
```

---

## Configuration

All tunable constants live in `utils/config.py`:

```python
CLIP_MODEL_NAME = "ViT-B-32"    # model variant
CLIP_PRETRAINED = "openai"      # checkpoint
EMBEDDING_DIM   = 512           # output vector size
IMAGE_SIZE      = 224           # CLIP input resolution
BATCH_SIZE      = 64            # images per forward pass (tune to RAM)
TOP_K           = 10            # default search results
```

**Batch size guidance:**

| Hardware | Safe batch size |
|---|---|
| CPU, 8 GB RAM | 64 |
| CPU, 16 GB RAM | 128 |
| GPU, 4 GB VRAM | 128 |
| GPU, 8 GB VRAM | 256 |
| GPU, 16 GB VRAM | 512 |

---

## FAISS index types

Three index types are implemented and benchmarked:

| Index | Recall@10 | Latency (5k vecs) | Memory | Use case |
|---|---|---|---|---|
| `IndexFlatIP` | 100% exact | ~0.5 ms | low | baseline, testing |
| `IndexHNSWFlat` | ~99% | ~0.3 ms | higher | production default |
| `IndexIVFFlat` | ~93–99% | ~0.2 ms | low | memory-constrained |

Run the benchmark to compare all three on your machine:

```bash
python indexing/benchmark.py
```

Switch index type by changing `build_index.py` to call `build_hnsw_index()` or
`build_ivf_index()` from `indexing/ann_indexes.py`.

**Key HNSW parameters:**

| Param | Default | Effect |
|---|---|---|
| `M` | 32 | edges per node — higher = better recall, more memory |
| `ef_construction` | 200 | build quality — higher = better graph, slower build |
| `ef_search` | 128 | runtime recall dial — tune without rebuilding |

**Key IVF parameters:**

| Param | Default | Effect |
|---|---|---|
| `nlist` | `sqrt(N)` | number of Voronoi cells |
| `nprobe` | 8 | cells searched per query — tune without rebuilding |

---

## Incremental indexing

Add new images to the index without rebuilding from scratch:

```bash
# drop new images into data/raw/<class_name>/
# then run:
python indexing/incremental.py
```

Only images not already in `image_paths.json` are embedded. Compatible with
`IndexFlatIP` and `IndexHNSWFlat`. IVF indexes require a full rebuild —
k-means centroids must be retrained when the vector distribution changes.

---

## Notebooks

| Notebook | What it shows |
|---|---|
| `visualise_embeddings.ipynb` | UMAP projection of 512-d embeddings coloured by class — confirms semantic clustering |
| `test_retrieval.ipynb` | query by existing image, visualise top-K grid, brute-force latency scaling |
| `benchmark_viz.ipynb` | recall vs latency curves for HNSW ef_search and IVF nprobe sweeps |

```bash
pip install -r requirements.txt   # includes jupyterlab
jupyter lab
```

---

## Tests

```bash
# API server must be running first
python main.py

# in a second terminal
python tests/test_api.py
```

Covers: `/health`, `/stats`, `/search` with real image, `/search` with invalid
file (expects 415), `/image/{id}`.

---

## Production notes

**Embedding cache.** Repeat queries with identical image bytes hit an
in-process LRU cache (128 entries) and skip CLIP inference entirely — saving
~80–150ms per hit on CPU, ~10ms on GPU. Cache stats visible at `GET /metrics`.

**Model warmup.** One dummy forward pass runs at startup to absorb PyTorch's
cold-start penalty (~300ms CPU, ~100ms GPU). First user request sees normal
latency.

**Structured logging.** Every log line is JSON — machine-parseable by Datadog,
Loki, CloudWatch. Every request gets a UUID `X-Request-ID` header for
cross-service tracing.

**File limits.** Uploads are capped at 10 MB before PIL decoding. Content-type
validation rejects non-images before touching the encoder.

**Metadata filtering.** Post-filter results by label or score range. Fetches
`k × 3` candidates before filtering to maintain the requested result count
after losses.

**Scaling beyond 5k images.** The system architecture does not change — only
the FAISS index type and hardware requirements do. At 1M images:
- HNSW search stays at ~1–3ms (CPU) or ~0.3ms (GPU)
- Embedding generation parallelises with `DataLoader(num_workers=4)`
- GPU inference raises throughput from ~38 to ~400+ images/sec
- The API layer scales horizontally — FAISS index is read-only at query time

---

## Cosine similarity score guide

| Score | Interpretation |
|---|---|
| > 0.95 | near-identical images |
| 0.80 – 0.95 | same object, different angle or lighting |
| 0.65 – 0.80 | same semantic category |
| < 0.65 | weak or coincidental similarity |

---

## Phases completed

| Phase | What was built |
|---|---|
| 1 | architecture, embeddings, cosine similarity, ANN concepts |
| 2 | CIFAR-10 dataset download, image loader, preprocessing pipeline |
| 3 | CLIP embedding pipeline, L2 normalisation, UMAP visualisation |
| 4 | exact FAISS flat index, retrieval, brute-force latency benchmark |
| 5 | HNSW and IVF ANN indexes, recall vs latency benchmarks |
| 6 | FastAPI backend — /search, /health, /stats, /image/{id} |
| 7 | Streamlit frontend — upload, results grid, score chart |
| 8 | LRU cache, structured logging, request middleware, incremental indexing, metadata filtering, /metrics |