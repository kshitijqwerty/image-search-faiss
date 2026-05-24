"""
Downloads CIFAR-10 and writes each image to disk as a JPEG, organised by class.

Saving to disk (rather than keeping in memory) mirrors production systems
where images live in object storage (S3, GCS) and are streamed in batches.
It also lets us build a real file-based loader and inspect images manually.
"""

import json
from pathlib import Path

import torchvision
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

from utils.config import RAW_DIR, MODELS_DIR

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def download_and_save(max_images: int = 5000) -> None:
    """
    Pull CIFAR-10 via torchvision and persist images as JPEGs.

    Directory layout after running:
        data/raw/
            airplane/00000.jpg
            cat/00001.jpg
            ...

    max_images: cap total saves so iteration stays fast during development.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = torchvision.datasets.CIFAR10(
        root=str(RAW_DIR),
        train=True,
        download=True,
        transform=T.ToTensor(),  # uint8 [0,255] → float32 [0,1]
    )

    saved_paths: list[str] = []
    to_pil = T.ToPILImage()

    for idx, (tensor, label_idx) in enumerate(tqdm(dataset, desc="Saving images")):
        if idx >= max_images:
            break

        label_name = CIFAR10_CLASSES[label_idx]
        class_dir  = RAW_DIR / label_name
        class_dir.mkdir(exist_ok=True)

        img_path = class_dir / f"{idx:05d}.jpg"
        to_pil(tensor).save(img_path, quality=95)
        saved_paths.append(str(img_path))

    # image_paths.json is the image-ID-to-path mapping used throughout the system.
    # FAISS returns integer indices; we resolve them back to file paths via this list.
    # In production this would be a database table or a key-value store.
    with open(MODELS_DIR / "image_paths.json", "w") as f:
        json.dump(saved_paths, f, indent=2)

    print(f"Saved {len(saved_paths)} images → {RAW_DIR}")
    print(f"Path index written → {MODELS_DIR / 'image_paths.json'}")


if __name__ == "__main__":
    download_and_save(max_images=5000)