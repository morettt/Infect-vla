"""Collect the four training shards with a 100 ms PPO policy."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import hashlib
import threading
import json
import random
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from train import HERE, EXCLUDED, ReactionEnv, PracticeEnv, EXTENDED_SIZE, choose, write_json

sys.path.insert(0, str(HERE.parents[1] / "benchmark"))
from eval_dt600 import browser_page, BrowserPage, key_names

SHARDS = [
    ("mossbound_round0_reaction100_visual", 3, 50008),
    ("mossbound_round0_reaction100_visual_100k", 3, 50018),
    ("mossbound_dt600_20k", 1, 20379),
    ("mossbound_dt600_100k", 1, 79621),
]


def rollout(env, model, seed, sampling_seed):
    view, _ = env.reset(options={"map_seed": seed})
    sampler = np.random.default_rng(sampling_seed)
    actions = []
    while True:
        action = choose(model, view, sampler)
        actions.append(action)
        view, _, done, timeout, info = env.step(action)
        if done or timeout:
            return actions, info["trial"]


def render(page, directory, seed, stride, actions, trial, full):
    page.eval(f"benchmark.begin({seed},60,true)")
    page.last_picture = None
    frames = []
    for i in range(0, len(actions), stride):
        block = actions[i:i+stride]
        if i // stride < full:
            image = f"images/{seed}_{i:04d}.jpg"
            path = directory / image
            jpeg = page.picture()
            if path.exists():
                if path.read_bytes() != jpeg:
                    raise RuntimeError(f"Existing screenshot differs: {path}")
            else:
                temp = path.with_suffix(".tmp")
                temp.write_bytes(jpeg)
                temp.replace(path)
            label = {"mask": block[0]} if stride == 1 else {"masks": block}
            frames.append(dict(image=image, at_ms=i*100, **label))
        end = page.eval(f"benchmark.advance({json.dumps(list(map(key_names, block)))})")
    if not end or any(end[k] != trial[k] for k in ("score","reason","game_seconds","cleared")):
        raise RuntimeError(f"Replay mismatch on {seed}")
    return dict(seed=seed, frames=frames)


def collect(model, root, shards=SHARDS, workers=8, resume=False, teacher_hash=None):
    used = set(EXCLUDED)
    rng = random.Random(40266011)
    cls = PracticeEnv if model.observation_space.shape == (EXTENDED_SIZE,) else ReactionEnv
    env = cls(excluded=EXCLUDED)
    local = threading.local()
    with ExitStack() as resources:
        resources.callback(env.close)
        lock = threading.Lock()

        def replay(*args):
            if not hasattr(local, "page"):
                with lock:
                    browser = resources.enter_context(browser_page())
                    local.page = BrowserPage(browser.address)
                    resources.callback(local.page.close)
            row = render(local.page, *args)
            directory, seed = args[:2]
            write_json(directory / "maps" / f"{seed}.json", dict(teacher=teacher_hash, row=row))
            return row

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for name, stride, target in shards:
                directory = root / name
                (directory / "images").mkdir(parents=True, exist_ok=resume)
                (directory / "maps").mkdir(exist_ok=resume)
                pending, maps = deque(), []
                scheduled = completed = 0
                while scheduled < target or pending:
                    while scheduled < target and len(pending) < workers * 2:
                        seed = rng.getrandbits(32)
                        if seed in used:
                            continue
                        used.add(seed)
                        sampling_seed = rng.getrandbits(63)
                        saved = directory / "maps" / f"{seed}.json"
                        if saved.exists():
                            record = json.loads(saved.read_bytes())
                            row = record["row"]
                            if not teacher_hash or record["teacher"] != teacher_hash or row["seed"] != seed:
                                raise ValueError(f"Different teacher or seed: {saved}")
                            for frame in row["frames"]:
                                if not (directory / frame["image"]).is_file():
                                    raise FileNotFoundError(frame["image"])
                            full = len(row["frames"])
                            job = None
                        else:
                            actions, trial = rollout(env, model, seed, sampling_seed)
                            full = round(trial["game_seconds"] * 120) // (12 * stride)
                            job = pool.submit(replay, directory, seed, stride, actions, trial, full)
                            row = None
                        size = full if stride == 1 else max(0, full-4)
                        scheduled += size
                        pending.append((job, row, size))
                    job, row, size = pending.popleft()
                    maps.append(job.result() if job else row)
                    completed += size
                    print(name, completed, "/", target, flush=True)
                manifest = directory / "data.json"
                data = dict(source="ppo-reaction100", maps=maps)
                if manifest.exists() and json.loads(manifest.read_bytes()) != data:
                    raise ValueError(f"Different existing manifest: {manifest}")
                write_json(manifest, data)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=str, default=str(HERE / "output/best.zip"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    collect(PPO.load(args.teacher, device="cpu"), HERE.parent / "train-data",
            workers=args.workers, resume=args.resume,
            teacher_hash=hashlib.sha256(Path(args.teacher).read_bytes()).hexdigest())
