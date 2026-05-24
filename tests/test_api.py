import mimetypes
import requests
from pathlib import Path

BASE = "http://localhost:8000/api/v1"


def _image_files(image_path: str) -> dict:
    """
    Build a files dict with explicit content type.
    mimetypes.guess_type covers jpg/png/webp reliably from the extension.
    Falls back to image/jpeg if the extension is unrecognised.
    """
    path        = Path(image_path)
    mime, _     = mimetypes.guess_type(path.name)
    mime        = mime or "image/jpeg"
    return {"file": (path.name, open(path, "rb"), mime)}


def test_health():
    r = requests.get(f"{BASE}/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["index_size"] > 0
    print(f"  /health  OK — {data['index_size']} vectors, {data['index_type']}")


def test_stats():
    r = requests.get(f"{BASE}/stats")
    assert r.status_code == 200
    data = r.json()
    assert data["embedding_dim"] == 512
    print(f"  /stats   OK — {data['total_images']} images")


def test_search(image_path: str):
    r = requests.post(f"{BASE}/search", files=_image_files(image_path))
    assert r.status_code == 200, r.text
    data = r.json()
    assert len(data["results"]) > 0
    top = data["results"][0]
    print(f"  /search  OK — {len(data['results'])} results in {data['query_time_ms']:.1f}ms")
    print(f"           top result: {top['label']}  score={top['score']}")


def test_invalid_file():
    r = requests.post(
        f"{BASE}/search",
        files={"file": ("test.txt", b"not an image", "text/plain")},
    )
    assert r.status_code == 415, f"Expected 415, got {r.status_code}"
    print("  /search  415 on non-image  OK")


def test_get_image(image_id: int = 0):
    r = requests.get(f"{BASE}/image/{image_id}")
    assert r.status_code == 200
    assert "image" in r.headers["content-type"]
    print(f"  /image/{image_id}  OK — {len(r.content)} bytes")


if __name__ == "__main__":
    sample = next(Path("data/raw").rglob("*.jpg"))
    print(f"Using sample image: {sample}\n")

    test_health()
    test_stats()
    test_search(str(sample))
    test_invalid_file()
    test_get_image(0)
    print("\nAll tests passed.")