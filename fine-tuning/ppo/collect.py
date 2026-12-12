"""Collect the four training shards with a 100 ms PPO policy."""
import argparse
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


def collect(model, root, shards=SHARDS):
    used = set(EXCLUDED)
    rng = random.Random(40266011)
    cls = PracticeEnv if model.observation_space.shape == (EXTENDED_SIZE,) else ReactionEnv
    env = cls(excluded=EXCLUDED)
    with browser_page() as browser:
        page = BrowserPage(browser.address)
        try:
            for name, stride, target in shards:
                directory = root / name
                (directory / "images").mkdir(parents=True, exist_ok=False)
                maps, count = [], 0
                while count < target:
                    seed = rng.getrandbits(32)
                    if seed in used:
                        continue
                    used.add(seed)
                    view, _ = env.reset(options={"map_seed": seed})
                    sampler = np.random.default_rng(rng.getrandbits(63))
                    actions = []
                    while True:
                        action = choose(model, view, sampler)
                        actions.append(action)
                        view, _, done, timeout, info = env.step(action)
                        if done or timeout:
                            break
                    trial = info["trial"]
                    full = round(trial["game_seconds"] * 120) // (12 * stride)
                    frames = []
                    page.eval(f"benchmark.begin({seed},60,true)")
                    page.last_picture = None
                    for i in range(0, len(actions), stride):
                        block = actions[i:i+stride]
                        if i // stride < full:
                            image = f"images/{seed}_{i:04d}.jpg"
                            (directory / image).write_bytes(page.picture())
                            label = {"mask": block[0]} if stride == 1 else {"masks": block}
                            frames.append(dict(image=image, at_ms=i*100, **label))
                        end = page.eval(f"benchmark.advance({json.dumps(list(map(key_names, block)))})")
                    if not end or any(end[k] != trial[k] for k in ("score","reason","game_seconds","cleared")):
                        raise RuntimeError(f"Replay mismatch on {seed}")
                    maps.append(dict(seed=seed, frames=frames))
                    count += len(frames) if stride == 1 else max(0, len(frames)-4)
                    print(name, count, "/", target, flush=True)
                write_json(directory / "data.json", dict(source="ppo-reaction100", maps=maps))
        finally:
            page.close()
            env.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=str, default=str(HERE / "output/best.zip"))
    args = parser.parse_args()
    collect(PPO.load(args.teacher, device="cpu"), HERE.parent / "train-data")
