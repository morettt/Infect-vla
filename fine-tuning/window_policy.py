"""Original 300 ms token layout used to initialize the 600 ms model."""

import train_vit as base

CONTEXT = 5
TURN = [base.USER] + [base.PAD] * base.CONFIG["image_tokens"] + [base.ASSISTANT]
IMAGE_TOKENS = base.CONFIG["image_tokens"]
LABELS = base.STEPS + 1
TURN_LENGTH = len(TURN) + LABELS
CONFIG = {**base.CONFIG, "max_length": 1 + CONTEXT * TURN_LENGTH}
