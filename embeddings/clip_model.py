"""
CLIP model wrapper.

Isolates all model-loading logic in one place so the rest of the system
never imports open_clip directly. If the model changes (ViT-L-14, SigLIP,
etc.), only this file needs updating.
"""

import torch
import torch.nn.functional as F
import open_clip

from utils.config import CLIP_MODEL_NAME, CLIP_PRETRAINED, EMBEDDING_DIM


class CLIPEncoder:
    """
    Thin wrapper around open_clip's image encoder.

    Only the vision encoder is loaded — the text encoder is unused
    for image-to-image retrieval and skipped to save memory.
    """

    def __init__(self) -> None:
        # Torch Backend Preference
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
            
        # Print the selected device setup
        if self.device.type == "cuda":
            gpu_name = torch.cuda.get_device_name(self.device)
            print(f"Using device: {self.device.type.upper()} ({gpu_name})")
        else:
            print(f"Using device: {self.device.type.upper()}")

        print(f"Loading CLIP {CLIP_MODEL_NAME} ({CLIP_PRETRAINED}) on {self.device}...")

        # open_clip returns (model, train_transform, val_transform).
        # We build our own transform in image_loader.py so the transforms
        # returned here are intentionally discarded.
        model, _, _ = open_clip.create_model_and_transforms(
            CLIP_MODEL_NAME,
            pretrained=CLIP_PRETRAINED,
        )

        # eval() disables dropout and batch-norm training behaviour.
        # Required for deterministic, correct inference.
        self.model = model.to(self.device).eval()

        # Confirm the projection head outputs the expected dimension.
        # Catches mismatches early if someone switches model variants.
        assert self.model.visual.output_dim == EMBEDDING_DIM, (
            f"Expected embedding dim {EMBEDDING_DIM}, "
            f"got {self.model.visual.output_dim}"
        )

        print(f"CLIP loaded — embedding dim: {EMBEDDING_DIM}")

    @torch.no_grad()
    def encode(self, batch: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of preprocessed image tensors.

        Args:
            batch: float32 tensor of shape [B, 3, 224, 224],
                   already normalised by build_transform().

        Returns:
            L2-normalised embeddings of shape [B, 512], float32.

        torch.no_grad() is mandatory for inference:
          - disables gradient tracking - memory reduction
          - disables autograd overhead - faster forward pass
          Without it, PyTorch stores activations for a backward pass
          that will never happen.

        F.normalize with p=2 divides each vector by its L2 norm,
        producing unit vectors. After this operation:
            torch.norm(output, dim=1) approx 1.0 for all rows.
        """
        batch = batch.to(self.device)
        features = self.model.encode_image(batch)       # [B, 512] raw
        return F.normalize(features, p=2, dim=1)        # [B, 512] unit vectors