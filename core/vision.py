"""Frozen pretrained ViT-B/16 with its positional grid interpolated to 448px."""
from torchvision.models import vit_b_16
from torchvision.models.vision_transformer import interpolate_embeddings
import torch

from core.model_files import VISION_FILENAME, require_model

def load_vision(device):
    weights = torch.load(require_model(VISION_FILENAME), map_location="cpu", weights_only=True)
    weights=interpolate_embeddings(image_size=448,patch_size=16,model_state=weights,interpolation_mode='bicubic')
    model=vit_b_16(weights=None,image_size=448)
    model.load_state_dict(weights,strict=True)
    return model.to(device).eval().requires_grad_(False)
