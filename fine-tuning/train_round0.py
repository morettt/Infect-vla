"""Train the fixed 300 ms policy before DT600 adaptation."""
import argparse
import math
from pathlib import Path
import sys

# Share this module with the training loop when invoked as a script.
if __name__ == "__main__":
    sys.modules["train_round0"] = sys.modules[__name__]

import train_dt600 as trainer
from train_dt600 import TRAIN_DATA, ROOT, base, policy, torch, yaml
from torch.utils.checkpoint import checkpoint

FORMAT = "mossbound_vit_window5_v1"
TURN = policy.TURN
LENGTH = len(TURN) + 4
CONFIG = {**base.CONFIG, "max_length": 1 + 5 * LENGTH}
HASHES = ("feda6b4cce35f32c1d7bf11a5c9c7872489413e70702a920f2aea8cf97c4cfec",
          "479194722d990eb1b8557fcce1c4f1f976c46e9e9a23adc72b1619b398a44695")


class Round0Windows:
    def __init__(self, previous, data):
        self.paths, self.ranges, labels, ends = [], [], [], []
        seeds = set()
        for root, expected in zip((previous, data), HASHES):
            first = len(labels)
            for row in trainer.read_maps(root, expected):
                if row["seed"] in seeds:
                    raise ValueError("Duplicate map")
                seeds.add(row["seed"])
                start = len(labels)
                for frame in row["frames"]:
                    self.paths.append(root / frame["image"])
                    labels.append([base.ACTION_OFFSET + m for m in frame["masks"]] + [base.END])
                ends.extend(range(start + 4, len(labels)))
            self.ranges.append((root, first, len(labels)))
        self.labels = torch.tensor(labels)
        self.indices = torch.tensor(ends)[:, None] + torch.arange(-4, 1)
        if not len(self):
            raise ValueError("No complete Round 0 windows")

    def __len__(self):
        return len(self.indices)


class Batches:
    def __init__(self, dataset, size, rng):
        self.dataset, self.size, self.rng = dataset, size, rng

    def __len__(self):
        return math.ceil(len(self.dataset) / self.size)

    def __iter__(self):
        order = list(range(len(self.dataset)))
        self.rng.shuffle(order)
        for i in range(0, len(order), self.size):
            indices = self.dataset.indices[order[i:i+self.size]]
            labels = self.dataset.labels[indices]
            n = len(indices)
            turns = torch.cat((torch.tensor(TURN).expand(n, 5, -1), labels), dim=2)
            ids = torch.cat((torch.full((n, 1), base.BOS), turns.flatten(1)), dim=1)
            outputs = len(TURN) + torch.arange(5)[:, None] * LENGTH + torch.arange(4)
            yield ids[:, :-1], torch.arange(ids.size(1)-1), 2 + torch.arange(5)*LENGTH, torch.empty(0), indices, labels.flatten(1), outputs.flatten()


class Round0Policy(base.ClickTransformer):
    def forward(self, ids, features, times_unused, positions, starts, outputs):
        x = self.embedding(ids)
        indices = starts[:, None] + torch.arange(policy.IMAGE_TOKENS, device=x.device)
        x[:, indices.flatten()] = self.projector(features.flatten(1, 2)).to(x.dtype)
        x = x + self.position(positions)[None]
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=False) if self.training else block(x)
        return self.head(self.norm(x[:, outputs]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=TRAIN_DATA)
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    previous = args.data_root / "mossbound_round0_reaction100_visual"
    data = args.data_root / "mossbound_round0_reaction100_visual_100k"
    params = yaml.safe_load((ROOT / "round0.yaml").read_text(encoding="utf-8"))
    if args.check_data:
        ds = Round0Windows(previous, data)
        print(f"{len(ds.paths)} images, {len(ds)} windows")
    else:
        cache = ROOT / "cache" / "round0"
        trainer.train(data, ROOT / "round0-output", cache / "new", None, previous, cache / "old", params)
