"""Frozen pretrained ViT-B/16 with its positional grid interpolated to 448px."""
from torchvision.models import vit_b_16,ViT_B_16_Weights
from torchvision.models.vision_transformer import interpolate_embeddings
import torch

from model_files import MODEL_DIR, VISION_FILENAME

def load_vision(device):
    local_weights = MODEL_DIR / VISION_FILENAME
    if local_weights.is_file():
        weights = torch.load(local_weights, map_location="cpu", weights_only=True)
    else:
        weights = ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True)
    weights=interpolate_embeddings(image_size=448,patch_size=16,model_state=weights,interpolation_mode='bicubic')
    model=vit_b_16(weights=None,image_size=448)
    model.load_state_dict(weights,strict=True)
    return model.to(device).eval().requires_grad_(False)
