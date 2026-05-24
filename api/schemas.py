"""
Pydantic models for all API request and response bodies.

Pydantic does three things here:
  1. Validates incoming data (wrong types -> 422 before handler runs)
  2. Serialises outgoing data (Python objects -> JSON automatically)
  3. Documents the API (FastAPI generates OpenAPI schema from these)
"""

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    """Single retrieved image with its similarity metadata."""
    rank:       int   = Field(..., ge=1,   description="1-based rank in results")
    image_id:   int   = Field(..., ge=0,   description="Row index in embedding matrix")
    image_path: str   = Field(...,         description="Absolute path to image file on disk")
    score:      float = Field(..., ge=-1.0, le=1.0, description="Cosine similarity score")
    label:      str   = Field(...,         description="Class label derived from directory name")


class SearchResponse(BaseModel):
    """Full response envelope for /search."""
    query_time_ms: float             = Field(..., description="End-to-end server latency in ms")
    results:       list[SearchResult] = Field(..., description="Top-K results, descending by score")


class HealthResponse(BaseModel):
    status:       str  = Field(default="ok")
    index_size:   int  = Field(..., description="Number of vectors in the FAISS index")
    model:        str  = Field(..., description="CLIP model variant in use")
    index_type:   str  = Field(..., description="FAISS index class name")


class StatsResponse(BaseModel):
    total_images:   int   = Field(..., description="Images in the index")
    embedding_dim:  int   = Field(..., description="Embedding vector dimensionality")
    index_type:     str   = Field(..., description="FAISS index class name")
    top_k_default:  int   = Field(..., description="Default K for search")