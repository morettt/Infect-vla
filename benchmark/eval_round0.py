"""Evaluate saved Round 0 EMA weights on the fixed 36-game benchmark."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import eval_dt600 as bench

sys.path.insert(0, str(bench.BENCH.parent / "fine-tuning"))

import torch
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

from core.predictor import Predictor, benchmark_sampler, inference_dtype, validate_history
from train_round0 import FORMAT, LENGTH, TURN, Round0Policy, base


class Round0Predictor(Predictor):
    def __init__(self, path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = inference_dtype(self.device)
        state = torch.load(path, map_location="cpu", weights_only=True)
        config = state["config"]
        if config["format"] != FORMAT:
            raise ValueError("Expected Round 0 EMA weights")
        self.epoch = state["epoch"]
        self.model = Round0Policy(base.VOCAB_SIZE, config["model_config"])
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()
        self.vision = base.load_vision(self.device)
        self.transform = Compose((
            Resize(tuple(config["image_size"]), interpolation=InterpolationMode.BILINEAR),
            ToTensor(), Normalize([.485, .456, .406], [.229, .224, .225]),
        ))

    @torch.inference_mode()
    def predict(self, pictures, times, histories, seed, sequence):
        validate_history(times, histories)
        if any(len(group) != 3 for group in histories):
            raise ValueError("Round 0 requires 300 ms frame spacing")
        choose = benchmark_sampler(seed, sequence, self.device)
        ids = [base.BOS]
        for history in histories:
            ids.extend(TURN)
            ids.extend(base.ACTION_OFFSET + mask for mask in history)
            ids.append(base.END)
        ids.extend(TURN)
        masks = []
        with self.autocast():
            features = torch.stack(pictures).unsqueeze(0).to(self.device)
            if self.dtype == torch.float32:
                features = features.float()
            starts = 2 + torch.arange(len(pictures), device=self.device) * LENGTH
            for _ in range(3):
                tokens = torch.tensor([ids], device=self.device)
                positions = torch.arange(len(ids), device=self.device)
                output = positions[-1:]
                logits = self.model(tokens, features, None, positions, starts, output)
                mask = choose(logits[:, -1, base.ACTION_OFFSET:]).item()
                masks.append(mask)
                ids.append(base.ACTION_OFFSET + mask)
        return masks


def evaluate(checkpoint, workers):
    directory = checkpoint.parent / "benchmark36" / checkpoint.stem
    directory.mkdir(parents=True, exist_ok=True)
    plan_path = bench.BENCH / "plan.json"
    conditions = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "temperature": .55,
        "delay_ms": 0,
    }
    metadata = directory / "conditions.json"
    if metadata.exists() and bench.read(metadata) != conditions:
        raise ValueError(f"Benchmark inputs changed for {directory}")
    bench.write(metadata, conditions)
    summary = directory / "summary.json"
    if summary.is_file():
        print(checkpoint.name, bench.read(summary), flush=True)
        return
    result = bench.evaluate(directory, checkpoint, "0", bench.read(plan_path), workers,
                            predictor_factory=Round0Predictor)
    bench.write(summary, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--watch", type=Path, help="Evaluate EMA files as they appear in this directory")
    parser.add_argument("--until", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if (args.checkpoint is None) == (args.watch is None):
        parser.error("Specify a checkpoint or --watch")
    if args.workers < 1 or args.until < 1:
        parser.error("workers and until must be positive")
    torch.set_num_threads(4)
    if args.checkpoint is not None:
        evaluate(args.checkpoint, args.workers)
    else:
        for epoch in range(1, args.until + 1):
            checkpoint = args.watch / f"ema_{epoch}.pt"
            if not checkpoint.is_file():
                print(f"Waiting for {checkpoint}", flush=True)
            while not checkpoint.is_file():
                time.sleep(5)
            evaluate(checkpoint, args.workers)


if __name__ == "__main__":
    main()
