"""Five timestamped views, variable executed-action history, six future actions."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from core import model_config as base

CONTEXT = 5
STEPS = MAX_GAP = 6
TURN = [base.USER] + [base.PAD] * base.CONFIG['image_tokens'] + [base.ASSISTANT]
IMAGE_TOKENS = base.CONFIG['image_tokens']
TURN_LENGTH = len(TURN) + STEPS + 1
MAX_LENGTH = 1 + CONTEXT * TURN_LENGTH
FORMAT = "mossbound_vit_window5_dt600_v1"
CONFIG = {**base.CONFIG, "max_length": MAX_LENGTH}


def pack(turns, future=()):
    """Keep variable histories packed, using stable per-turn position IDs."""
    if not 1 <= len(turns) <= CONTEXT or len(future) > STEPS:
        raise ValueError("Invalid context or future length")
    ids, positions, images = [base.BOS], [0], []
    for i, history in enumerate(turns):
        final = i == len(turns) - 1
        if final and history or not final and not 1 <= len(history) <= MAX_GAP:
            raise ValueError("Expected only the actions executed before the next frame")
        position = 1 + i * TURN_LENGTH
        images.append(len(ids) + 1)
        ids.extend(TURN)
        positions.extend(range(position, position + len(TURN)))
        actions = future if final else history
        if any(not 0 <= mask < 16 for mask in actions):
            raise ValueError("Invalid keyboard mask")
        ids.extend(base.ACTION_OFFSET + mask for mask in actions)
        positions.extend(range(position + len(TURN), position + len(TURN) + len(actions)))
        if not final:
            ids.append(base.END)
            positions.append(position + TURN_LENGTH - 1)
    return ids, positions, images


class WindowPolicyDT600(base.ClickTransformer):
    def __init__(self, vocab_size, config):
        super().__init__(vocab_size, config)
        width = config["width"]
        self.delta_time = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        nn.init.zeros_(self.delta_time[-1].weight)
        nn.init.zeros_(self.delta_time[-1].bias)

    def load_base_weights(self, weights):
        state = dict(weights)
        source = state["position.weight"]
        target = self.position.weight.detach().clone()
        target[0] = source[0]
        for i in range(CONTEXT):
            start = 1 + i * TURN_LENGTH
            previous = 1 + i * (len(TURN) + 4)
            reused = len(TURN) + 3
            target[start:start + reused] = source[previous:previous + reused]
            target[start + reused:start + TURN_LENGTH] = source[previous + reused]
        state["position.weight"] = target
        missing, extra = self.load_state_dict(state, strict=False)
        if extra or set(missing) != {f"delta_time.{name}" for name, _ in self.delta_time.named_parameters()}:
            raise ValueError(f"Unexpected base checkpoint difference: {missing}, {extra}")

    def embed_context(self, ids, vision, delta_seconds, position_ids, image_starts):
        x = self.embedding(ids)
        starts = image_starts.unsqueeze(-1) + torch.arange(IMAGE_TOKENS, device=ids.device)
        projected = self.projector(vision)
        projected = projected + self.delta_time(delta_seconds.unsqueeze(-1)).unsqueeze(2)
        image_ids = starts.flatten(1).unsqueeze(-1).expand(-1, -1, x.size(-1))
        x = x.scatter(1, image_ids, projected.flatten(1, 2).to(x.dtype))
        return x + self.position(position_ids)

    def forward(self, ids, vision, delta_seconds, position_ids, image_starts, outputs):
        x = self.embed_context(ids, vision, delta_seconds, position_ids, image_starts)
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=False) if self.training and torch.is_grad_enabled() else block(x)
        x = x.gather(1, outputs.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        return self.head(self.norm(x))

    def prefill(self, ids, vision, delta_seconds, position_ids, image_starts):
        x = self.embed_context(ids, vision, delta_seconds, position_ids, image_starts)
        caches = []
        for block in self.blocks:
            x, cache = block.prefill(x, STEPS - 1)
            caches.append(cache)
        return self.head(self.norm(x[:, -1])), caches

    def decode(self, token, position_id, caches, position):
        x = self.embedding(token) + self.position(position_id)
        for block, cache in zip(self.blocks, caches):
            x = block.decode(x, cache, position)
        return self.head(self.norm(x[:, -1]))


@torch.inference_mode()
def generate(model, features, times_ms, history, choose):
    """Generate a chunk whose first 100 ms slot starts at the newest image."""
    if len(times_ms) != len(history) + 1 or any(t >= u for t, u in zip(times_ms, times_ms[1:])):
        raise ValueError("Invalid capture timeline")
    device = features.device
    delta = torch.tensor([[(t - times_ms[-1]) / 1000 for t in times_ms]], device=device)
    ids, positions, images = pack([*history, []])

    def tensor(items):
        return torch.tensor([items], device=device)

    logits, caches = model.prefill(tensor(ids), features, delta, tensor(positions), tensor(images))
    step_positions = tensor(list(range(positions[-1] + 1, positions[-1] + STEPS)))
    masks = []
    for step in range(STEPS):
        mask = choose(logits[:, base.ACTION_OFFSET:])
        masks.append(mask)
        if step + 1 < STEPS:
            logits = model.decode(mask + base.ACTION_OFFSET, step_positions[:, step:step + 1],
                                  caches, len(ids) + step)
    return torch.cat(masks, dim=1)[0].tolist()
