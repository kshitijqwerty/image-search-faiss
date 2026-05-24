"""
HTTP client for the FastAPI backend.

All network calls live here. The rest of the frontend imports from
this module and never calls requests directly. If the API URL changes
or authentication is added later, only this file needs updating.
"""

from dataclasses import dataclass

import requests
from requests.exceptions import ConnectionError, Timeout

# points to the FastAPI server — change to a remote URL for deployment
API_BASE = "http://localhost:8000/api/v1"
TIMEOUT  = 30   # seconds — CLIP inference on CPU can take a moment


@dataclass
class SearchResult:
    rank:       int
    image_id:   int
    image_path: str
    score:      float
    label:      str


@dataclass
class SearchResponse:
    query_time_ms: float
    results:       list[SearchResult]


@dataclass
class HealthStatus:
    status:     str
    index_size: int
    model:      str
    index_type: str
    reachable:  bool   # False when the server is down entirely


def health() -> HealthStatus:
    """
    Check whether the FastAPI backend is up and ready.
    Returns a HealthStatus with reachable=False on connection error
    rather than raising — the UI handles the error display.
    """
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        r.raise_for_status()
        data = r.json()
        return HealthStatus(
            status=data["status"],
            index_size=data["index_size"],
            model=data["model"],
            index_type=data["index_type"],
            reachable=True,
        )
    except (ConnectionError, Timeout):
        return HealthStatus(
            status="unreachable",
            index_size=0,
            model="",
            index_type="",
            reachable=False,
        )


def search(image_bytes: bytes, filename: str, k: int = 10) -> SearchResponse:
    """
    Upload a query image and retrieve similar images.

    Args:
        image_bytes: raw bytes of the uploaded image.
        filename:    original filename — used to infer MIME type.
        k:           number of results to return.

    Raises:
        RuntimeError: on non-200 response or network failure.
    """
    import mimetypes
    mime, _ = mimetypes.guess_type(filename)
    mime    = mime or "image/jpeg"

    try:
        r = requests.post(
            f"{API_BASE}/search",
            files={"file": (filename, image_bytes, mime)},
            params={"k": k},
            timeout=TIMEOUT,
        )
    except (ConnectionError, Timeout) as exc:
        raise RuntimeError(
            "Could not reach the API server. "
            "Make sure `python main.py` is running."
        ) from exc

    if r.status_code != 200:
        detail = r.json().get("detail", r.text)
        raise RuntimeError(f"API error {r.status_code}: {detail}")

    data = r.json()
    return SearchResponse(
        query_time_ms=data["query_time_ms"],
        results=[SearchResult(**item) for item in data["results"]],
    )


def image_url(image_id: int) -> str:
    """
    Returns the URL to fetch an image by its integer ID.
    Streamlit's st.image() can load directly from a URL.
    """
    return f"{API_BASE}/image/{image_id}"