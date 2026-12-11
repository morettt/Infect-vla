"""Disk-backed, resumable frozen ViT features for the enlarged Round 0 run."""

import hashlib
import os
from pathlib import Path
import shutil


def load_features(base, paths, output, cache, sources):
    import torch
    from reaction100_round0 import read, write

    shape = (len(paths), base.CONFIG["image_tokens"], base.CONFIG["vision_width"])
    elements = shape[0] * shape[1] * shape[2]
    total_bytes = elements * 2
    fingerprint = hashlib.sha256(Path(base.__file__).read_bytes())
    for root, _ in sources:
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
