"""Token conventions and frozen vision encoder shared by the local runners."""
from core.architecture import ClickTransformer, CONFIG as ARCH_CONFIG
from core.vision import load_vision

PAD, BOS, USER, ASSISTANT, END = range(5)
ACTION_OFFSET = 5
VOCAB_SIZE = 21
CONFIG = {**ARCH_CONFIG, "image_tokens": 785}
