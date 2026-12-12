import json
import os
from pathlib import Path
import subprocess

import gymnasium as gym
from gymnasium import spaces
import numpy as np

KEYS = ("上", "下", "左", "右")
ENTITY_COUNT = 32
ENTITY_TYPES = 15
PLAYER_FIELDS = 10
ENTITY_FIELDS = 1 + ENTITY_TYPES + 8
OBS_SIZE = PLAYER_FIELDS + ENTITY_COUNT * ENTITY_FIELDS
NORMALIZATION = {
    "version": 1, "kind": "fixed", "shape": [OBS_SIZE], "bounds": [-1, 1],
    "viewport_world": [864, 540], "view_pixels": [640, 400], "velocity_divisor": 900,
    "max_hearts": 3, "entities": ENTITY_COUNT, "entity_types": ENTITY_TYPES,
}


class NodeGame:
    def __init__(self):
        entry = Path(__file__).with_name("headless.cjs")
        self.process = subprocess.Popen(
            [os.environ.get("MOSSBOUND_NODE", "node"), str(entry)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
        )

    def send(self, command, **fields):
        self.process.stdin.write(json.dumps({"command": command, **fields}) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Node game exited with status {self.process.poll()}")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def encode(state):
    values = np.zeros(OBS_SIZE, dtype=np.float32)
    values[:PLAYER_FIELDS] = state["player"]
    slots = values[PLAYER_FIELDS:].reshape(ENTITY_COUNT, ENTITY_FIELDS)
    if state["entities"]:
        entities = np.asarray(state["entities"], dtype=np.float32)
        rows = np.arange(len(entities))
        slots[rows, 0] = 1
        slots[rows, 1 + entities[:, 0].astype(np.intp)] = 1
        slots[rows, 1 + ENTITY_TYPES:] = entities[:, 1:]
    return np.clip(values, -1, 1, out=values)


def reward_for(before, after, reason, progress_scale=0.1, obstacle_bonus=0.0):
    return (
        (after["score"] - before["score"]) * progress_scale
        + (after.get("obstacles_passed", 0) - before.get("obstacles_passed", 0)) * obstacle_bonus
        + (after["cleared"] - before["cleared"]) * 3
        - (after["damage"] - before["damage"])
        + (10 if reason == "cleared" else 0)
        - (5 if reason == "lost" else 0)
        - 0.01
    )
