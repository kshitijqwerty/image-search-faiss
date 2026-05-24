"""
Image discovery, loading, and preprocessing.

Responsibilities:
  - Walk a directory tree and collect image paths
  - Apply the CLIP preprocessing pipeline to each image
  - Yield fixed-size batches of tensors ready for the encoder

This module has no knowledge of CLIP or FAISS — it only deals with
images and tensors. Keeping that boundary clean makes it easy to swap
the encoder later without touching the data pipeline.
"""

from pathlib import Path
from typing import Generator

import torch
import torchvision.transforms as T
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from utils.config import IMAGE_SIZE, BATCH_SIZE

# Per-channel mean and std CLIP was trained with (ImageNet distribution).
# Skipping normalisation causes the model to see a different pixel distribution
# than it was trained on, which degrades embedding quality noticeably.
_MEAN = (0.48145466, 0.4578275,  0.40821073)
_STD  = (0.26862954, 0.26130258, 0.27577711)


def build_transform() -> T.Compose:
    """
    CLIP preprocessing pipeline — must match the transform used during
    CLIP's original training exactly.

    Resize:      scale shortest edge to IMAGE_SIZE (bicubic, preserves aspect ratio)
    CenterCrop:  take the centre IMAGE_SIZE × IMAGE_SIZE square
    ToTensor:    PIL uint8 [0,255] → float32 [0,1], shape [3, H, W]
    Normalize:   shift to ImageNet distribution so CLIP sees familiar statistics
    """
    return T.Compose([
        T.Resize(IMAGE_SIZE, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(IMAGE_SIZE),
        T.ToTensor(),
        T.Normalize(mean=_MEAN, std=_STD),
    ])


def discover_images(root_dir: Path) -> list[Path]:
    """
    Recursively collect all image files under root_dir.

    Returns a sorted list so the order is deterministic across runs.
    Order matters: position in this list becomes the image's integer ID
    in the FAISS index. Changing the order after building the index
    corrupts retrieval results.
    """
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    paths = sorted(
        p for p in root_dir.rglob("*")
        if p.suffix.lower() in extensions
    )
    print(f"Discovered {len(paths)} images under {root_dir}")
    return paths


def load_image(path: Path, transform: T.Compose) -> torch.Tensor | None:
    """
    Load a single image and apply the preprocessing transform.

    Returns None for corrupt or unreadable files so batch processing
    can skip them gracefully. In production, failures would go to a
    dead-letter queue for later inspection rather than silent skips.

    .convert("RGB") handles edge cases: grayscale (L), RGBA with alpha
    channel, CMYK from print-sourced files.
    """
    try:
        img = Image.open(path).convert("RGB")
        return transform(img)   # → [3, 224, 224] float32
    except (UnidentifiedImageError, OSError) as exc:
        print(f"WARNING skipping {path.name}: {exc}")
        return None


def image_batches(
    paths: list[Path],
    batch_size: int = BATCH_SIZE,
) -> Generator[tuple[list[Path], torch.Tensor], None, None]:
    """
    Yield (batch_paths, batch_tensor) pairs for the full path list.

    batch_tensor shape: [B, 3, 224, 224]

    Batching exists for two reasons:
      1. Memory — loading all images at once at 224x224 float32 costs
         N x 3 x 224 x 224 x 4 bytes ≈ 600 MB for 5 000 images.
      2. Throughput — the encoder processes a batch of 64 almost as fast
         as a single image because PyTorch parallelises across cores.

    The final batch is smaller than batch_size when len(paths) % batch_size != 0.
    Callers must handle variable batch size.
    """
    transform = build_transform()
    batch_paths:   list[Path]         = []
    batch_tensors: list[torch.Tensor] = []

    for path in tqdm(paths, desc="Loading images"):
        tensor = load_image(path, transform)
        if tensor is None:
            continue

        batch_paths.append(path)
        batch_tensors.append(tensor)

        if len(batch_tensors) == batch_size:
            yield batch_paths, torch.stack(batch_tensors)
            batch_paths, batch_tensors = [], []

    if batch_tensors:   # flush the final partial batch
        yield batch_paths, torch.stack(batch_tensors)