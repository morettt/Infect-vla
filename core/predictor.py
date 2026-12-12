"""Load the timestamp-conditioned policy and serve its six keyboard segments."""

from io import BytesIO
import math

from contextlib import nullcontext

from PIL import Image
import torch
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

from core import model_config as base
from core import window_policy_dt600 as policy


def history_steps(gap_ms):
    return math.floor(gap_ms / 100 + .5)


def validate_history(times, histories):
    pairs = list(zip(times, times[1:]))
    if not 1 <= len(times) <= policy.CONTEXT or len(histories) != len(pairs):
        raise ValueError("Wrong number of timestamps or action groups")
    if any(not math.isfinite(t) for t in times):
        raise ValueError("Frame timestamps must be finite")
    for (before, after), masks in zip(pairs, histories):
        if (not 0 < after - before or not 1 <= history_steps(after - before) <= policy.MAX_GAP
                or len(masks) != history_steps(after - before)
                or any(type(mask) is not int or not 0 <= mask < 16 for mask in masks)):
            raise ValueError("History actions do not match frame timestamps")


def inference_dtype(device):
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return torch.bfloat16
    if major >= 7:
        return torch.float16
    return torch.float32


class Predictor:
    def __init__(self, path, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.dtype = inference_dtype(self.device)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        if cfg["format"] != policy.FORMAT:
            raise ValueError("This server requires a 600 ms checkpoint")
        self.epoch = ckpt["epoch"]
        self.model = policy.WindowPolicyDT600(base.VOCAB_SIZE, cfg["model_config"]).to(self.device).eval()
        self.model.load_state_dict(ckpt["model"])
        self.vision = base.load_vision(self.device)
        self.transform = Compose((Resize(tuple(cfg["image_size"]), interpolation=InterpolationMode.BILINEAR),
                                  ToTensor(), Normalize([.485,.456,.406],[.229,.224,.225])))

    def autocast(self):
        if self.dtype != torch.float32:
            return torch.autocast("cuda", dtype=self.dtype)
        return nullcontext()

    @torch.inference_mode()
    def encode(self, jpeg):
        with Image.open(BytesIO(jpeg)) as image:
            pixels = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with self.autocast():
            patches = self.vision._process_input(pixels)
            return self.vision.encoder(torch.cat([self.vision.class_token, patches], dim=1))[0].half()

    @torch.inference_mode()
    def predict(self, pictures, times, histories, seed, sequence):
        validate_history(times,histories)
        with self.autocast():
            features = torch.stack([data.to(self.device) for data in pictures])[None]
            if self.dtype == torch.float32:
                features = features.float()
            return policy.generate(self.model, features, times, histories, benchmark_sampler(seed, sequence, self.device))


def benchmark_sampler(seed, sequence, device):
    generator = torch.Generator(device=device)
    generator.manual_seed((seed + sequence * 6364136223846793005) % (2**63 - 1))

    def choose(logits):
        return torch.multinomial((logits.float() / .55).softmax(dim=-1), 1, generator=generator)

    return choose
