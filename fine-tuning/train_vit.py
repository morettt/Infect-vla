"""Frozen ViT extraction, token constants and checkpoint I/O from the original trainer."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from PIL import Image
import torch
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

from core.architecture import ClickTransformer, CONFIG as PVZ_CONFIG
from vision import load_vision

ROOT = Path(__file__).resolve().parent
KEYS = ("上", "下", "左", "右")
BITS = {key: 1 << i for i, key in enumerate(KEYS)}
PAD, BOS, USER, ASSISTANT, END = range(5)
ACTION_OFFSET = 5
STEPS = 3
VOCAB_SIZE = ACTION_OFFSET + (1 << len(KEYS))
CONFIG = {**PVZ_CONFIG, "max_length": 1024, "image_tokens": 785}
PREFIX = [BOS, USER] + [PAD] * CONFIG["image_tokens"] + [ASSISTANT]
FORMAT = "mossbound_vit_b16_transformer_keyboard_v1"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def extract_features(paths):
    transform = Compose([
        Resize((448, 448), interpolation=InterpolationMode.BILINEAR),
        ToTensor(),
        Normalize([.485, .456, .406], [.229, .224, .225]),
    ])

    def read(path):
        with Image.open(path) as image:
            return transform(image.convert("RGB"))

    vision = load_vision("cuda")
    buffer = torch.empty((len(paths), CONFIG["image_tokens"], CONFIG["vision_width"]), dtype=torch.float16)
    started = time.monotonic()
    print(f"Extracting frozen ViT features from {len(paths)} images", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
        for start in range(0, len(paths), 16):
            pixels = torch.stack(list(pool.map(read, paths[start:start + 16]))).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                patches = vision._process_input(pixels)
                values = vision.encoder(torch.cat([vision.class_token.expand(len(pixels), -1, -1), patches], dim=1))
            buffer[start:start + len(values)].copy_(values)
            completed = start + len(values)
            if start % 256 == 0 or completed == len(paths):
                status = {"phase": "extracting", "completed_images": completed, "total_images": len(paths),
                          "seconds": round(time.monotonic() - started, 1)}
                write_json(ROOT / "progress.json", status)
                print(json.dumps(status), flush=True)
    del vision
    torch.cuda.empty_cache()
    return buffer
