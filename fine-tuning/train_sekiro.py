"""Frozen ViT + five consecutive views -> six independent keyboard/mouse steps."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.vision import load_vision

OUT = Path(__file__).parent / "sekiro-v1-output"
DATA = ROOT / "train-data-storage-folder-3d"
CLIPS = """20261215-084141-463294 20261215-090151-343107 20261215-100015-571694
20261215-100635-598016 20261215-110005-685306 20261215-111516-432214
20261215-112109-941252 20261215-112601-462426 20261215-113040-986076
20261215-113514-931006""".split()
KEYS = "W A S D Space LeftShift MouseLeft MouseRight MouseMiddle R".split()
REPORT = "MouseLeft MouseRight Space LeftShift MouseMiddle".split()
POS = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50, 64, 80, 100, 128, 160, 200, 256]
BINS = [[-v for v in reversed(p)] + [0] + p for p in (POS, POS[:-3])]
BATCH, EPOCHS, DECAY = 32, 15, 0.999
VISION = "vit_b16_c867db91_448_cls_grid4_v1"


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def dataset():
    paths, targets, deltas, train, val, hashes = [], [], [], [], [], []
    for i, clip in enumerate(CLIPS):
        folder = DATA / clip
        meta = json.loads((folder / "session.json").read_bytes())
        assert meta["interval_ms"] == 100 and not meta["error"]
        raw = (folder / "samples.jsonl").read_bytes()
        hashes.append(hashlib.sha256(raw).hexdigest())
        prev = None
        for line in raw.splitlines():
            row = json.loads(line)
            path = folder / row["image"]
            if prev is None or prev["segment"] != row["segment"]:
                first = len(paths)
            else:
                assert int(path.stem) == int(paths[-1].stem) + 1
                assert 50_000 < row["at_us"] - prev["at_us"] < 150_000
            assert row["duration_ms"] == 600 and len(row["keys"]) == len(row["mouse_deltas"]) == 6
            if len(paths) - first >= 4:
                (train if i < 8 else val).append(len(paths))
            paths.append(path)
            targets.append([[float(k in step) for k in KEYS] for step in row["keys"]])
            deltas.append(row["mouse_deltas"])
            prev = row
    assert len(train) == 14743 and len(val) == 3826 and max(train) < min(val) - 4
    return paths, torch.tensor(targets), torch.tensor(deltas), torch.tensor(train), torch.tensor(val), hashes


def read_image(path):
    with Image.open(path) as im:
        return pil_to_tensor(im.convert("RGB").resize((448, 448), Image.Resampling.BICUBIC))


@torch.no_grad()
def features(paths, ids):
    cache = OUT / VISION
    cache.mkdir(exist_ok=True)
    result = torch.empty(len(paths), 17, 768, dtype=torch.float16, device="cuda")
    vit = None
    mean = torch.tensor([.485, .456, .406], device="cuda")[:, None, None]
    std = torch.tensor([.229, .224, .225], device="cuda")[:, None, None]
    chunks = sorted(set(i // 256 for i in ids))
    with ThreadPoolExecutor(4) as pool:
        for n, chunk in enumerate(chunks):
            start = chunk * 256
            files = paths[start:start + 256]
            digest = hashlib.sha256()
            for path in files:
                st = path.stat()
                digest.update(f"{path.parent.parent.name}/{path.name}/{st.st_size}/{st.st_mtime_ns}".encode())
            dest = cache / (digest.hexdigest() + ".pt")
            if not dest.exists():
                if vit is None:
                    vit = load_vision("cuda")
                pieces = []
                for j in range(0, len(files), 16):
                    x = torch.stack(list(pool.map(read_image, files[j:j+16]))).cuda()
                    x = (x.float() / 255 - mean) / std
                    with torch.autocast("cuda", dtype=torch.float16):
                        patches = vit._process_input(x)
                        z = vit.encoder(torch.cat([vit.class_token.expand(len(x), -1, -1), patches], 1))
                        grid = z[:, 1:].transpose(1, 2).reshape(len(x), 768, 28, 28)
                        spatial = F.avg_pool2d(grid, 7).flatten(2).transpose(1, 2)
                        pieces.append(torch.cat([z[:, :1], spatial], 1).half())
                block = torch.cat(pieces).cpu()
                if not torch.isfinite(block).all():
                    raise ValueError("Nonfinite visual features")
                save(block, dest)
            result[start:start+len(files)] = torch.load(dest, weights_only=True)
            print(f"ViT cache {n+1}/{len(chunks)}", flush=True)
    return result


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 192))
        self.pos = nn.Parameter(torch.randn(1, 85, 192) * .02)
        self.queries = nn.Parameter(torch.randn(1, 6, 192) * .02)
        layer = nn.TransformerEncoderLayer(192, 6, 768, .1, "gelu", batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, 3, nn.LayerNorm(192), enable_nested_tensor=False)
        self.heads = nn.ModuleList(nn.Linear(192, k) for k in [10, *map(len, BINS)])

    def forward(self, x):
        views = self.project(x.float().flatten(1, 2)) + self.pos
        z = self.net(torch.cat([views, self.queries.expand(len(x), -1, -1)], 1))[:, -6:]
        return [head(z) for head in self.heads]


def main(smoke):
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    paths, y, mouse, train, val, hashes = dataset()
    config = dict(clips=CLIPS, hashes=hashes, keys=KEYS, bins=BINS, vision=VISION,
                  batch=BATCH, epochs=EPOCHS, ema=DECAY, train=len(train), val=len(val))
    print("windows", len(train), len(val), flush=True)
    pos = y[train].sum((0, 1))
    weight = ((len(train)*6 - pos) / pos.clamp_min(1)).sqrt().clamp_max(4)
    print("pos_weight", dict(zip(KEYS, weight.tolist())), flush=True)
    ids = range(len(paths))
    if smoke:
        train, val = train[:BATCH], val[:BATCH]
        ids = [int(i)-j for i in torch.cat([train,val]) for j in range(5)]
    feat = features(paths, ids)
    torch.cuda.empty_cache()
    train, val, y, mouse = [x.cuda() for x in (train, val, y, mouse)]
    bins = [torch.tensor(b, device="cuda") for b in BINS]
    classes = [torch.bucketize(mouse[..., i].contiguous().clamp(b[0], b[-1]),
                               (b[:-1]+b[1:]).float()/2) for i,b in enumerate(bins)]
    offsets = torch.arange(-4, 1, device="cuda")
    bce = nn.BCEWithLogitsLoss(pos_weight=weight.cuda())
    model = Policy().cuda()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01, betas=(.9,.95))
    steps = EPOCHS * math.ceil(len(train)/BATCH)
    def schedule(step):
        t = min(1, (step+1)/steps)
        return t/.1 if t < .1 else .55 + .45 * math.cos(math.pi*(t-.1)/.9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    latest = OUT / "latest_checkpoint.pt"
    history = []
    if latest.exists() and not smoke:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Checkpoint configuration mismatch")
        for name, obj in (("model",model),("ema",ema),("optimizer",opt),("scheduler",scheduler)):
            obj.load_state_dict(state[name])
        history = state["history"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])

    def batch(net, idx):
        logits, dx, dy = net(feat[idx[:,None]+offsets])
        key_loss = bce(logits, y[idx])
        mouse_loss = sum(F.cross_entropy(z.transpose(1,2), target[idx])
                         for z,target in zip((dx,dy), classes)) / 2
        return torch.stack([key_loss+mouse_loss, key_loss, mouse_loss]), logits, dx, dy

    @torch.no_grad()
    def validate():
        totals = torch.zeros(5, device="cuda")
        counts = torch.zeros(3, 10, device="cuda")
        for idx in val.split(BATCH):
            losses, logits, dx, dy = batch(ema, idx)
            pred = torch.stack([b[z.argmax(-1)] for b,z in zip(bins,(dx,dy))], -1)
            totals[:3] += losses * len(idx)
            totals[3:] += (pred-mouse[idx]).abs().float().mean((0,1)) * len(idx)
            a, b = logits >= 0, y[idx].bool()
            counts += torch.stack([a & b, a, b]).sum((1,2))
        if not torch.isfinite(totals).all():
            raise ValueError("Nonfinite validation result")
        report = dict(zip(["loss","key_loss","mouse_loss","dx_mae","dy_mae"], (totals/len(val)).tolist()))
        for k in REPORT:
            tp, p, r = counts[:,KEYS.index(k)].tolist()
            report[k] = dict(precision=tp/max(1,p), recall=tp/max(1,r), f1=2*tp/max(1,p+r))
        return report

    for epoch in range(len(history)+1, EPOCHS+1):
        total = torch.zeros(3, device="cuda")
        for step, idx in enumerate(train.split(BATCH), 1):
            opt.zero_grad(set_to_none=True)
            losses, *_ = batch(model,idx)
            losses[0].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1-DECAY)
            total += losses.detach()*len(idx)
            if step % 100 == 0:
                print("epoch", epoch, "step", step, "loss", losses[0].item(), flush=True)
        report = dict(epoch=epoch, train_losses=(total/len(train)).tolist(), validation=validate())
        print(json.dumps(report), flush=True)
        if smoke:
            print("SMOKE OK", flush=True)
            return
        history.append(report)
        save(dict(config=config, ema=ema.state_dict(), epoch=epoch), OUT / f"ema_{epoch}.pt")
        save(dict(config=config, epoch=epoch, model=model.state_dict(), ema=ema.state_dict(),
                  optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), history=history,
                  rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), latest)
        (OUT/"history.json").write_text(json.dumps(history,indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
