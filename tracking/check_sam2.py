"""Quick check that SAM2 and its checkpoint load correctly."""
from pathlib import Path

import torch

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# Select device
device = "mps" if torch.backends.mps.is_available() else "cpu"

print("Using device:", device)

# Load model
checkpoint = str(Path(__file__).resolve().parent.parent / "sam2" / "checkpoints" / "sam2.1_hiera_tiny.pt")
model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"

sam2_model = build_sam2(
    model_cfg,
    checkpoint,
    device=device
)

predictor = SAM2ImagePredictor(sam2_model)

print("SAM 2 loaded successfully!")