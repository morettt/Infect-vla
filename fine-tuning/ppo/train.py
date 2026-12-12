"""Evaluate and continue a strictly visible, search-free 100 ms PPO teacher."""
import argparse
from collections import Counter
from functools import partial
import json
import yaml
from pathlib import Path
from statistics import mean, median

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import FloatSchedule
from stable_baselines3.common.vec_env import SubprocVecEnv

from env import OBS_SIZE, NodeGame, encode, reward_for

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE.parents[1] / "benchmark/plan.json").read_bytes())
EXCLUDED = set(json.loads((HERE / "excluded.json").read_bytes()))
assert {t["seed"] for t in PLAN["trials"]} <= EXCLUDED


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data), encoding="utf8")
    temp.replace(path)


@torch.no_grad()
def choose(model, observation, rng, normalizer=None, temperature=1.0):
    if normalizer is not None:
        observation = normalizer.normalize_obs(observation)
    tensor = model.policy.obs_to_tensor(observation)[0]
    distribution = model.policy.get_distribution(tensor).distribution
    if temperature == 0:
        return int(distribution.logits[0].argmax().item())
    probabilities = distribution.probs[0] if temperature == 1 else (distribution.logits[0] / temperature).softmax(-1)
    probabilities = probabilities.cpu().numpy().astype(np.float64)
    return int(rng.choice(len(probabilities), p=probabilities / probabilities.sum()))


TEMPERATURE = 1.
ROLLOUT = 512


class ReactionEnv(gym.Env):
    def __init__(self, *, seconds=60, excluded=(), diagnostic=False):
        self.seconds = seconds
        self.excluded = frozenset(excluded)
        self.diagnostic = diagnostic
        self.action_space = spaces.Discrete(16)
        self.observation_space = spaces.Box(-1., 1., (OBS_SIZE,), dtype=np.float32)
        self.node = None
        self.status = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        candidate = (options or {}).get("map_seed")
        if candidate is None:
            while candidate is None or candidate in self.excluded:
                candidate = int(self.np_random.integers(0, 2**32, dtype=np.uint64))
        if candidate in self.excluded or not 0 <= int(candidate) < 2**32:
            raise ValueError(f"Invalid or excluded map: {candidate}")
        if self.node is None:
            self.node = NodeGame()
        result = self.node.send("reset", seed=int(candidate), seconds=self.seconds)
        self.status = result["status"]
        self.segments = self.empty = self.right = 0
        self.stage3_time = None
        return encode(result["state"]), {"map_seed": candidate}

    def step(self, action):
        if self.status is None or not self.action_space.contains(action):
            raise ValueError(f"Invalid 100 ms decision: {action}")
        action = int(action)
        result = self.node.send("step", action=action, debug=self.diagnostic)
        after, end = result["status"], result["end"]
        ticks = after["ticks"] - self.status["ticks"]
        if not 0 < ticks <= 12 or not end and ticks != 12:
            raise RuntimeError("Simulation deviated from the 100 ms decision grid")
        self.segments += 1
        self.right += bool(action & 8)
        self.empty += action == 0
        if after["cleared"] >= 2 and self.stage3_time is None:
            self.stage3_time = after["ticks"] / 120
        reason = end["reason"] if end else None
        reward = reward_for(self.status, after, reason, progress_scale=3.)
        self.status = after if end is None else None
        info = {}
        if end:
            info["trial"] = {**end, "segments": self.segments, "right": self.right, "empty": self.empty,
                             "stage3_entry_seconds": self.stage3_time,
                             "cause": result["last_hit"] if reason == "lost" and self.diagnostic else reason}
        return encode(result["state"]), reward, reason in ("lost", "cleared"), reason == "time", info

    def close(self):
        if self.node is not None:
            self.node.close()
            self.node = None
        self.status = None


def evaluate(model, env, entries):
    rows = []
    for entry in entries:
        view, _ = env.reset(options={"map_seed": int(entry["seed"])})
        rng = np.random.default_rng(int(entry["sampling_seed"]))
        while True:
            action = choose(model, view, rng, temperature=TEMPERATURE)
            view, _, terminal, truncated, info = env.step(action)
            if terminal or truncated:
                rows.append({**info["trial"], "sampling_seed": str(entry["sampling_seed"]),
                             "repeat": entry["repeat"]})
                break
    counts = Counter(r["cause"] for r in rows)
    timings = [r["stage3_entry_seconds"] for r in rows if r["stage3_entry_seconds"] is not None]
    segments = sum(r["segments"] for r in rows)
    assert set(counts) <= {"pit", "collision", "time", "cleared"}
    return {"decisions": model.num_timesteps, "temperature": TEMPERATURE,
            "trials": len(rows), "mean_score": mean(r["score"] for r in rows),
            "median_score": median(r["score"] for r in rows),
            "stages_cleared": sum(r["cleared"] for r in rows),
            "all_three_cleared": counts["cleared"], "pit_deaths": counts["pit"],
            "collision_deaths": counts["collision"], "timeouts": counts["time"],
            "right_share": sum(r["right"] for r in rows) / segments,
            "empty_share": sum(r["empty"] for r in rows) / segments,
            "reached_stage3": len(timings), "mean_stage3_entry_seconds": mean(timings) if timings else None}, rows


class Checkpoints(BaseCallback):
    def __init__(self, env, entries, output, interval):
        super().__init__()
        self.env, self.entries, self.output = env, entries, output
        self.interval = interval
        self.history = []
        self.best = -1.
        self.stable = False

    def save(self, name):
        temp = self.output / f"{name}.tmp.zip"
        self.model.save(temp)
        temp.replace(self.output / f"{name}.zip")

    def check(self):
        stats, rows = evaluate(self.model, self.env, self.entries)
        self.history.append(stats)
        if stats["mean_score"] > self.best:
            self.best = stats["mean_score"]
            self.save("best")
            write_json(self.output / "best_validation.json", stats)
            write_json(self.output / "best_trials.json", rows)
        write_json(self.output / "validation_history.json", self.history)
        self.stable = len(self.history) >= 3 and all(r["mean_score"] >= 85 for r in self.history[-3:])
        print(json.dumps({"validation": stats, "best": self.best}), flush=True)

    def _on_training_start(self):
        self.next_check = self.num_timesteps + self.interval
        self.check()

    def _on_rollout_start(self):
        if self.num_timesteps >= self.next_check:
            self.check()
            self.next_check += self.interval

    def _on_step(self):
        return not self.stable

    def _on_training_end(self):
        if not self.stable and self.history[-1]["decisions"] != self.num_timesteps:
            self.check()
        self.save("last")
        write_json(self.output / "status.json", {"phase": "done", "decisions": self.num_timesteps,
                   "best": self.best, "reason": "stable_85" if self.stable else "step_budget"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    args = parser.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    val = ReactionEnv(diagnostic=True)
    env = SubprocVecEnv([partial(ReactionEnv, excluded=EXCLUDED)] * cfg["workers"])
    try:
        peak, minimum = cfg["peak_lr"], cfg["min_lr"]
        opts = dict(device="cpu", clip_range=cfg["clip"], n_epochs=5, ent_coef=.005,
                    n_steps=ROLLOUT, target_kl=.02, batch_size=256, verbose=1)
        if args.resume:
            model = PPO.load(args.resume, env=env, **opts)
        else:
            model = PPO("MlpPolicy", env, seed=43, policy_kwargs=dict(net_arch=[128, 128]), **opts)
        env.seed(43)
        model.learning_rate = lambda remaining: minimum + (peak - minimum) * max(0., remaining)
        model.lr_schedule = FloatSchedule(model.learning_rate)
        callback = Checkpoints(val, PLAN["trials"], args.output, cfg["interval"])
        model.learn(total_timesteps=cfg["steps"], callback=callback, reset_num_timesteps=False)
    finally:
        env.close()
        val.close()


if __name__ == "__main__":
    main()
