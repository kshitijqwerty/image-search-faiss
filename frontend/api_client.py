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


def search(
    image_bytes: bytes,
    filename: str,
    k: int = 10,
    min_score: float = 0.0,
    max_score: float = 1.0,
    labels: list[str] | None = None,
) -> SearchResponse:
    """
    Upload a query image and retrieve similar images.

    Args:
        image_bytes: raw bytes of uploaded image
        filename: original filename
        k: number of results
        min_score: minimum similarity threshold
        max_score: maximum similarity threshold
        labels: optional label filters

    Raises:
        RuntimeError: on API/network failure
    """
    import mimetypes

    # validation
    if not image_bytes:
        raise RuntimeError("Empty image upload.")
    if min_score > max_score:
        raise RuntimeError("min_score cannot exceed max_score.")

    mime, _ = mimetypes.guess_type(filename)
    mime = mime or "image/jpeg"

    # request params
    params = {
        "k": k,
        "min_score": min_score,
        "max_score": max_score,
    }
    if labels:
        params["label_filter"] = ",".join(labels)

    # API request

    try:
        r = requests.post(
            f"{API_BASE}/search",
            files={
                "file": (
                    filename,
                    image_bytes,
                    mime,
                )
            },
            params=params,
            timeout=TIMEOUT,
        )
    except (ConnectionError, Timeout) as exc:
        raise RuntimeError(
            "Could not reach API server. "
            "Make sure `python main.py` is running."
        ) from exc

    except requests.RequestException as exc:
        raise RuntimeError(f"Network error: {exc}") from exc

    # error response
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text

        raise RuntimeError(
            f"API error {r.status_code}: {detail}"
        )

    # parse JSON
    try:
        data = r.json()

    except ValueError as exc:
        raise RuntimeError(
            "API returned invalid JSON response."
        ) from exc

    # response validation
    if "results" not in data:
        raise RuntimeError(
            "Malformed API response: missing `results`."
        )

    return SearchResponse(
        query_time_ms=data.get("query_time_ms", 0.0),
        results=[
            SearchResult(**item)
            for item in data["results"]
        ],
    )


def image_url(image_id: int) -> str:
    """
    Returns the URL to fetch an image by its integer ID.
    Streamlit's st.image() can load directly from a URL.
    """
    return f"{API_BASE}/image/{image_id}"