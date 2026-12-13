"""Fine-tune the five-view policy on variable-rate 600 ms teacher chunks."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import subprocess

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent))

import train_vit as base
from core import window_policy_dt600 as policy


TRAIN_DATA = ROOT / "train-data"
MANIFESTS = (
    "e12a6526b997765070de78ddb64acb626da745bae766ee99a75c6335127a7ea7",
    "69afc6e6013c507e27ae59274bd1df49063a895104a87612953b3eaf797b388b",
)
INITIAL_SHA = "963c94af5ccc3ac7638476d340befa6c3cb856eaa9ceda758a5d2f1f12952e68"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


def load_features(paths, output, cache, root):

    shape = (len(paths), base.CONFIG["image_tokens"], base.CONFIG["vision_width"])
    elements = shape[0] * shape[1] * shape[2]
    total_bytes = elements * 2
    # Keep existing caches valid after moving architecture.py into core/.
    source = Path(base.__file__).read_bytes().replace(b"from core.architecture ", b"from architecture ")
    fingerprint = hashlib.sha256(source)
    fingerprint.update((root / "data.json").read_bytes())
    for path in paths:
        stat = path.stat()
        fingerprint.update(f"{path}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    signature = fingerprint.hexdigest()

    cache.mkdir(parents=True, exist_ok=True)
    index = cache / "index.json"
    feature_file = cache / "features.fp16"
    completed = 0
    if index.is_file():
        manifest = read(index)
        if (manifest["signature"] != signature or manifest["shape"] != list(shape)
                or feature_file.stat().st_size != total_bytes):
            raise ValueError("Frozen ViT cache does not match the ordered training images")
        completed = manifest["completed"]
        if not 0 <= completed <= len(paths):
            raise ValueError("Invalid frozen ViT cache cursor")
    if completed == len(paths):
        print(f"Reusing frozen ViT cache: {completed} images", flush=True)
        return torch.from_file(str(feature_file), size=elements, dtype=torch.float16).view(shape)

    need = (len(paths) - completed) * shape[1] * shape[2] * 2
    if shutil.disk_usage(cache).free < need + 2 * 1024**3:
        raise RuntimeError(f"Frozen ViT cache requires {need / 1024**3:.2f} GiB more at {cache}")
    buffer = torch.from_file(str(feature_file), shared=True, size=elements, dtype=torch.float16).view(shape)
    print(f"Frozen ViT cache: {completed}/{len(paths)} images, {total_bytes / 1024**3:.2f} GiB", flush=True)
    with feature_file.open("r+b", buffering=0) as stream:
        while completed < len(paths):
            end = min(completed + 1024, len(paths))
            buffer[completed:end].copy_(base.extract_features(paths[completed:end]))
            os.fsync(stream.fileno())
            completed = end
            manifest = {"signature": signature, "shape": shape, "completed": completed}
            write(index, manifest)
            status = {"phase": "feature_cache", "completed_images": completed, "total_images": len(paths)}
            write(output / "progress.json", status)
            print(status, flush=True)
    return torch.from_file(str(feature_file), size=elements, dtype=torch.float16).view(shape)


class ModelEMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.parameters = dict(model.named_parameters())
        self.shadow = {name: param.detach().to(dtype=torch.float32, copy=True)
                       for name, param in self.parameters.items()}

    @torch.no_grad()
    def update(self, step):
        decay = min(self.decay, (1 + step) / (10 + step))
        weights = [param.detach().float() for param in self.parameters.values()]
        torch._foreach_lerp_(list(self.shadow.values()), weights, 1 - decay)

    @torch.no_grad()
    def load_state_dict(self, state):
        for name, value in self.shadow.items():
            value.copy_(state[name])


def read_maps(root, expected_hash):
    raw = (root / "data.json").read_bytes()
    data = json.loads(raw)
    if hashlib.sha256(raw).hexdigest() != expected_hash and data.get("source") != "ppo-reaction100":
        raise ValueError(f"Unexpected manifest: {root}")
    if data.get("source") == "ppo-reaction100":
        excluded = set(read(ROOT / "ppo/excluded.json"))
        interval = 300 if root.name.startswith("mossbound_round0") else 100
        for row in data["maps"]:
            if row["seed"] in excluded:
                raise ValueError("Excluded map in training data")
            for i, frame in enumerate(row["frames"]):
                masks = frame["masks"] if interval == 300 else [frame["mask"]]
                if (frame["at_ms"] != interval * i or len(masks) != interval // 100
                        or any(type(m) is not int or not 0 <= m < 16 for m in masks)):
                    raise ValueError(f"Invalid actions or timestamp in {root}, frame {i}")
    return data["maps"]


class TeacherWindows(Dataset):
    def __init__(self, data, rng, previous=None):
        self.paths, self.groups, self.indices = [], [], []
        self.ranges = []
        self.rng = rng
        all_maps = []
        roots = (previous, data)
        for root, expected_hash in zip(roots, MANIFESTS):
            first = len(self.paths)
            for row in read_maps(root, expected_hash):
                all_maps.append(row)
                frames = row["frames"]
                offset = len(self.paths)
                self.paths.extend(root / frame["image"] for frame in frames)
                self.groups.append((offset, frames))
                self.indices.extend((len(self.groups) - 1, i)
                                    for i in range(4 * policy.MAX_GAP, len(frames) - policy.STEPS + 1))
            self.ranges.append((root, first, len(self.paths)))
        if len({row["seed"] for row in all_maps}) != len(all_maps):
            raise ValueError("Training map seeds are not unique")
        if not self.indices:
            raise ValueError("No complete DT600 windows")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        group, latest = self.indices[index]
        first, frames = self.groups[group]
        indices = [latest]
        for _ in range(policy.CONTEXT - 1):
            indices.append(indices[-1] - self.rng.randint(1, policy.MAX_GAP))
        indices.reverse()
        history = [[frames[j]["mask"] for j in range(lo, hi)] for lo, hi in zip(indices, indices[1:])]
        future = [frames[j]["mask"] for j in range(latest, latest + policy.STEPS)]
        delta = [(frames[j]["at_ms"] - frames[latest]["at_ms"]) / 1000 for j in indices]
        ids, positions, images = policy.pack([*history, []], future)
        return ids[:-1], positions[:-1], images, delta, [first + j for j in indices], future


def collate(rows):
    length = max(len(row[0]) for row in rows)
    tokens, positions, images, times, indices, targets, outputs = [], [], [], [], [], [], []
    for ids, pos, image_starts, dt, frames, future in rows:
        tokens.append(ids + [base.PAD] * (length - len(ids)))
        positions.append(pos + [0] * (length - len(pos)))
        images.append(image_starts)
        times.append(dt)
        indices.append(frames)
        targets.append([base.ACTION_OFFSET + mask for mask in future])
        outputs.append(list(range(len(ids) - policy.STEPS, len(ids))))
    return tuple(torch.tensor(x) for x in (tokens, positions, images, times, indices, targets, outputs))


def resume_config(config, first_stage):
    if not first_stage:
        return config
    # The stopping epoch does not change the eight-epoch LR schedule.
    training = {key: value for key, value in config["training"].items() if key != "stop_epoch"}
    return {**config, "training": training}


def default_initial_checkpoint(output):
    if (output / "latest_checkpoint.pt").is_file():
        return Path(read(output / "config.json")["initial"])
    generated = ROOT / "round0-output"
    for epoch in (7, 6):
        path = generated / f"ema_{epoch}.pt"
        if path.is_file():
            return path
    return ROOT / "initial" / "round0_ema_6.pt"


def train(data, output, cache, initial, previous, previous_cache, params):
    torch.set_num_threads(4)
    torch.manual_seed(params["seed"])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("high")
    rng = random.Random(params["seed"])
    sampler_rng = torch.Generator().manual_seed(params["sampler_seed"])
    first_stage = initial is None
    if first_stage:
        from train_round0 import Round0Windows, Round0Policy, Batches, CONFIG, FORMAT
        dataset = Round0Windows(previous, data)
        loader = Batches(dataset, params["batch_size"], rng)
    else:
        digest = hashlib.sha256()
        with initial.open("rb") as checkpoint:
            for chunk in iter(lambda: checkpoint.read(8 << 20), b""):
                digest.update(chunk)
        state = torch.load(initial, map_location="cpu", weights_only=True)
        if state["epoch"] not in (6, 7) or state["config"]["format"] != "mossbound_vit_window5_v1":
            raise ValueError("Expected a Round 0 epoch 6 or 7 EMA")
        print(f"Initializing DT600 from Round 0 EMA epoch {state['epoch']}: {initial}", flush=True)
        dataset = TeacherWindows(data, rng, previous)
        loader = DataLoader(dataset, batch_size=params["batch_size"], shuffle=True, collate_fn=collate, generator=sampler_rng)
        CONFIG, FORMAT = policy.CONFIG, policy.FORMAT
    epochs = params["epochs"]
    steps = len(loader) * epochs
    warmup = params["warmup_steps"] if first_stage else round(steps * params["warmup_ratio"])
    peak, floor = params["peak_lr"], params["min_lr"]
    if not 0 <= warmup < steps or not 0 <= floor <= peak:
        raise ValueError("Invalid warmup or learning-rate range in the YAML config")
    model_config = {**CONFIG, "dropout": params["dropout"]}
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest_checkpoint.pt"
    config = {"format": FORMAT, "model_config": model_config, "image_size": [448, 448],
              "epochs": epochs, "batch_size": params["batch_size"], "steps": steps, "warmup": warmup, "peak_lr": peak,
              "min_lr": floor, "initial": str(initial), "frames": len(dataset.paths), "windows": len(dataset), "ema": params["ema_decay"],
              "training": params}
    config["data_sources"] = {str(root): last - first for root, first, last in dataset.ranges}
    if first_stage:
        config["total_windows"] = len(dataset)
    elif digest.hexdigest() != INITIAL_SHA:
        config["initial_sha256"] = digest.hexdigest()
        print("Using reproduced Round 0 EMA:", config["initial_sha256"], flush=True)
    cfg = output / "config.json"
    expected_config = resume_config(config, first_stage)
    if latest.exists() and resume_config(read(cfg), first_stage) != expected_config:
        raise ValueError("Checkpoint configuration differs")
    write(cfg, config)
    base.ROOT = output
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        shards = [
            (first, last, load_features(dataset.paths[first:last], output,
                                        cache if root == data else previous_cache, root))
            for root, first, last in dataset.ranges
        ]
    if first_stage:
        model = Round0Policy(base.VOCAB_SIZE, model_config)
    else:
        model = policy.WindowPolicyDT600(base.VOCAB_SIZE, model_config)
        model.load_base_weights(state["model"])
        del state
    model.cuda()
    first_shard = shards[0][2]
    feature_shape = first_shard.shape[1:]
    device_cache_rows = min(12_000, len(first_shard))
    device_features = first_shard[:device_cache_rows].cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak, betas=tuple(params["adam_betas"]),
                                  weight_decay=params["weight_decay"])
    ema = ModelEMA(model, params["ema_decay"])
    history, update = [], 0
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if resume_config(state["config"], first_stage) != expected_config:
            raise ValueError("Checkpoint configuration differs")
        history, update = state["history"], state["update"]
        assert update == state["ema_update"] == state["scheduler"]["step"] == len(loader) * len(history)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        ema.load_state_dict(state["ema"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        sampler_rng.set_state(state["sampler_rng"])
        rng.setstate(state["python_rng"])
        del state
        print(f"Resume from epoch {len(history) + 1}, next update {update + 1}", flush=True)
    stop = params["stop_epoch"] if first_stage else epochs
    for epoch in range(len(history) + 1, stop + 1):
        loss_sum = 0.
        model.train()
        for step, (ids, positions, images, times, indices, truth, outputs) in enumerate(loader, 1):
            update += 1
            lr = (peak * update / warmup if update <= warmup else
                  floor + (peak - floor) * (1 + math.cos(math.pi * (update - warmup) / (steps - warmup))) / 2)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            flat = indices.flatten()
            present = flat < device_cache_rows
            vision = torch.empty((len(flat), *feature_shape), dtype=torch.float16, device="cuda")
            vision[present.cuda()] = device_features[flat[present].cuda()]
            for first, last, features in shards:
                uncached = (~present) & (flat >= first) & (flat < last)
                if uncached.any():
                    vision[uncached.cuda()] = features[flat[uncached] - first].cuda()
            vision = vision.reshape(*indices.shape, *feature_shape)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids.cuda(), vision, times.cuda(), positions.cuda(), images.cuda(), outputs.cuda())
                loss = F.cross_entropy(logits.float().flatten(0, 1), truth.cuda().flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            ema.update(update)
            loss_sum += loss.item() * len(ids)
            if step == 1 or step % 100 == 0 or step == len(loader):
                status = {"epoch": epoch, "step": step, "steps": len(loader), "loss": loss.item(), "lr": lr}
                write(output / "progress.json", status)
                print(json.dumps(status), flush=True)
        report = {"epoch": epoch, "loss": loss_sum / len(dataset), "lr": lr}
        history.append(report)
        weights = {**model.state_dict(), **ema.shadow}
        weights["head.weight"] = weights["embedding.weight"]
        base.save_checkpoint(output / f"ema_{epoch}.pt", {"epoch": epoch, "config": config, "model": weights})
        base.save_checkpoint(latest, {"epoch": epoch, "config": config, "history": history, "update": update,
                                     "ema_update": update, "scheduler": {"step": update, "lr": lr},
                                     "model": model.state_dict(), "optimizer": optimizer.state_dict(), "ema": ema.shadow,
                                     "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                                     "sampler_rng": sampler_rng.get_state(), "python_rng": rng.getstate()})
        write(output / "history.json", history)
        print(json.dumps({"phase": "epoch_complete", **report}), flush=True)
        if first_stage:
            command = [sys.executable, str(ROOT.parent / "benchmark" / "eval_round0.py"),
                       str(output / f"ema_{epoch}.pt")]
            result = subprocess.run(command, check=False)
            if result.returncode:
                print(json.dumps({"phase": "benchmark_failed", "epoch": epoch,
                                  "returncode": result.returncode, "command": command}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=TRAIN_DATA / "mossbound_dt600_100k")
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "output")
    parser.add_argument("cache", type=Path, nargs="?", default=ROOT / "cache" / "new")
    parser.add_argument("initial", type=Path, nargs="?")
    parser.add_argument("--previous", type=Path, default=TRAIN_DATA / "mossbound_dt600_20k")
    parser.add_argument("--previous-cache", type=Path, default=ROOT / "cache" / "old")
    parser.add_argument("--check-data", action="store_true", help="Check the source manifests and sample packing without training")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as stream:
        params = yaml.safe_load(stream)
    if args.check_data:
        dataset = TeacherWindows(args.data, random.Random(params["seed"]), args.previous)
        inputs = collate([dataset[0], dataset[len(dataset) - 1]])
        print(f"{len(dataset.paths):,} frames, {len(dataset):,} windows, action targets {tuple(inputs[-2].shape)}")
    else:
        initial = args.initial if args.initial is not None else default_initial_checkpoint(args.output)
        train(args.data, args.output, args.cache, initial, args.previous, args.previous_cache, params)
