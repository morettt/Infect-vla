"""Evaluate a local 600 ms policy on the fixed 36-game suite."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
from statistics import mean, median
import subprocess
import sys
import tempfile
from threading import Lock
import time

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH.parent))

import torch
from browser import BrowserPage
from core.model_files import resolve_checkpoint
from core.predictor import Predictor, history_steps


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def key_names(mask):
    return [key for bit, key in enumerate("\u4e0a\u4e0b\u5de6\u53f3") if mask & (1 << bit)]


def find_browser():
    for name in ("chrome", "chromium", "msedge"):
        if path := shutil.which(name):
            return path
    for var in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        if root := os.getenv(var):
            for suffix in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
                path = Path(root) / suffix
                if path.is_file():
                    return path
    raise RuntimeError("Install Google Chrome or Microsoft Edge for benchmarking")


@contextmanager
def browser_page():
    for name in ("NO_PROXY", "no_proxy"):
        os.environ[name] = ",".join(filter(None, [os.environ.get(name), "localhost", "127.0.0.1"]))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        flags = ["--headless", "--mute-audio", "--no-first-run", "--disable-dev-shm-usage",
                 "--remote-debugging-port=0", "--user-data-dir=" + profile, "about:blank"]
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            flags.insert(0, "--no-sandbox")
        proc = subprocess.Popen([find_browser(), *flags], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            port = Path(profile) / "DevToolsActivePort"
            for _ in range(150):
                if port.exists() and (lines := port.read_text().splitlines()):
                    break
                if proc.poll() is not None:
                    raise RuntimeError(f"Browser exited ({proc.returncode})")
                time.sleep(.1)
            else:
                raise RuntimeError("Browser did not start")
            # Leave the first blank tab open while worker tabs come and go.
            yield argparse.Namespace(address=f"http://127.0.0.1:{lines[0]}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


TRACE_DEATH = """(() => {
  const oldHurt = hurt;
  window.finalHit = null;
  hurt = function(fall) {
    window.finalHit = {kind: fall ? "pit" : "collision", tick: Math.round(time * 120)};
    return oldHurt(fall);
  };
})()"""


def key(row):
    return row["seed"], row["repeat"], str(row["sampling_seed"])

def summarize(rows):
    reasons = Counter(row["outcome"] for row in rows)
    return {"trials": len(rows), "mean_score": mean(r["score"] for r in rows),
            "median_score": median(r["score"] for r in rows),
            "stages_cleared": sum(r["cleared"] for r in rows), "all_three_cleared": reasons["cleared"],
            "pit_deaths": reasons["pit"], "collision_deaths": reasons["collision"], "timeouts": reasons["time"],
            "early_deaths_under_15": sum(r["reason"] == "lost" and r["score"] < 15 for r in rows)}

ORIGINAL = (BENCH / "game_driver.js").read_text(encoding="utf-8")
assert ORIGINAL.count("function* advanceTicks(steps)") == ORIGINAL.count("    advanceTicks,") == 1
DRIVER = ORIGINAL.replace("function* advanceTicks(steps)", "function* advanceTicks(steps, count = Math.round(.1 / STEP))")
assert DRIVER.count("n < Math.round(.1 / STEP)") == 1
DRIVER = DRIVER.replace("n < Math.round(.1 / STEP)", "n < count").replace("    advanceTicks,", """
    advanceSpan(keys, count) {
      const iterator = advanceTicks([keys], count);
      let step = iterator.next();
      while (!step.done) step = iterator.next();
      return step.value;
    },
    advanceTicks,""")
CASES = ("0", "40", "200", "jitter")
SLOT_TICKS = 12
JITTER_CASES = {
    "jitter": ((150, 250), (200, 450)),
    "local_jitter": ((20, 120), (200, 450)),
    "latency_jitter": ((150, 250), None),
    "capture_jitter": ((200, 200), (200, 450)),
}


class TimelinePage(BrowserPage):
    def eval(self, expression):
        return super().eval(DRIVER if expression == ORIGINAL else expression)


def half_up(value):
    return math.floor(value + .5)


def splice_actions(actions, masks, stamped, arrival):
    # Use elapsed game ticks so a result landing on a boundary skips the old slot.
    expired = (arrival - stamped) // SLOT_TICKS
    if expired >= len(masks):
        return actions
    start = max(arrival, stamped + expired * SLOT_TICKS)
    updated = deque((at, mask) for at, mask in actions if at < start)
    updated.extend((max(arrival, stamped + i * SLOT_TICKS), masks[i])
                   for i in range(expired, len(masks)))
    return updated


def play(address, trial, seconds, model, lock, case):
    seed, repeat, sample_seed = key(trial)
    rng = random.Random(int(sample_seed) ^ 600_100)
    delay_range, cadence_range = JITTER_CASES[case] if case in JITTER_CASES else ((int(case), int(case)), None)
    page = TimelinePage(address)
    try:
        assert page.eval("[innerWidth,innerHeight,devicePixelRatio,typeof benchmark.advanceSpan]") == [640,400,1,"function"]
        page.eval(f"benchmark.begin({seed},{seconds})")
        page.eval(TRACE_DEATH)
        tick, capture, sequence, active, skipped = 0, 0, 0, 0, 0
        pending, end = None, None
        horizon = None
        exhausted = False
        exhaustion_count = exhaustion_ticks = discarded = 0
        actions = deque()
        frames = deque(maxlen=5)
        applied, delays, gaps = [], [], []
        while tick < seconds * 120:
            if pending and pending[0] == tick:
                arrival, stamped, masks = pending
                if arrival - stamped >= len(masks) * SLOT_TICKS:
                    discarded += 1
                else:
                    actions = splice_actions(actions, masks, stamped, arrival)
                    horizon = stamped + len(masks) * SLOT_TICKS
                    exhausted = False
                pending = None
            if capture == tick:
                cadence_ms = rng.randint(*cadence_range) if cadence_range else 300
                capture = tick + half_up(cadence_ms * .12)
                if pending:
                    skipped += 1
                else:
                    if frames:
                        gap = (tick - frames[-1][0]) / .12
                        gaps.append(round(gap, 1))
                        if not 1 <= history_steps(gap) <= 6:
                            frames.clear()
                    jpeg = page.picture()
                    times = [old / .12 for old,_ in frames] + [tick / .12]
                    starts = [old for old,_ in frames] + [tick]
                    # Once 5 views exist, only the last 4 belong to the next request.
                    if len(starts) == 6:
                        times, starts = times[1:], starts[1:]
                    history = [[applied[min(after - 1, before + i * 12 + 6)]
                                for i in range(history_steps((after-before)/.12))]
                               for before,after in zip(starts,starts[1:])]
                    with lock:
                        picture = model.encode(jpeg).cpu()
                        frames.append((tick,picture))
                        masks = model.predict([v for _,v in frames], times, history, int(sample_seed), sequence)
                    sequence += 1
                    delay_ms = rng.randint(*delay_range) if delay_range[0] != delay_range[1] else delay_range[0]
                    delays.append(delay_ms)
                    pending = (tick + half_up(delay_ms * .12), tick, masks)
                    if not delay_ms:
                        actions = splice_actions(actions, masks, tick, tick)
                        horizon = tick + len(masks) * SLOT_TICKS
                        exhausted = False
                        pending = None
            while actions and actions[0][0] <= tick:
                _, active = actions.popleft()
            next_tick = min(capture, pending[0] if pending else seconds*120,
                            actions[0][0] if actions else seconds*120, seconds*120)
            assert next_tick > tick
            end = page.eval(f"benchmark.advanceSpan({json.dumps(key_names(active))},{next_tick-tick})")
            final = round(end["game_seconds"] * 120) if end else next_tick
            if horizon is not None and final > horizon:
                if not exhausted:
                    exhaustion_count += 1
                    exhausted = True
                exhaustion_ticks += final - max(tick, horizon)
            applied.extend([active] * (final - tick))
            tick = final
            if end:
                break
        if end is None:
            raise RuntimeError("Game did not terminate")
        outcome = end["reason"]
        if outcome == "lost":
            event = page.eval("window.finalHit")
            assert event["tick"] == tick
            outcome = event["kind"]
        return {**end, "outcome": outcome, "repeat": repeat, "sampling_seed": sample_seed,
                "delay_range_ms": [min(delays),max(delays)], "skipped_captures": skipped,
                "capture_gap_range_ms": [min(gaps),max(gaps)] if gaps else [],
                "queue_exhaustions": exhaustion_count, "queue_exhausted_ticks": exhaustion_ticks,
                "expired_chunks": discarded}
    finally:
        page.close()


def evaluate(output, checkpoint, case, plan, workers, *, predictor_factory=Predictor):
    epoch = checkpoint.stem
    path = output / f"{epoch}_delay_{case}_trials.json"
    rows = read(path) if path.exists() else []
    expected = {key(row) for row in plan["trials"]}
    done = {key(row) for row in rows}
    assert len(rows) == len(done) and done <= expected and len(expected) == 36
    if done != expected:
        model, lock = predictor_factory(checkpoint), Lock()
        with browser_page() as browser, ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(play,browser.address,trial,plan["seconds_per_trial"],model,lock,case)
                    for trial in plan["trials"] if key(trial) not in done]
            for work in as_completed(jobs):
                rows.append(work.result())
                write(path,rows)
                if len(rows) % 6 == 0:
                    print(f"Epoch {epoch}, {case}: {len(rows)}/36",flush=True)
    assert len(rows)==len(expected) and {key(row) for row in rows}==expected
    result = summarize(rows)
    for field in ("skipped_captures", "queue_exhaustions", "expired_chunks"):
        result[field] = sum(row[field] for row in rows)
    print(epoch,case,result,flush=True)
    return result



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("--cases", nargs="+", choices=tuple(dict.fromkeys((*CASES, *JITTER_CASES))), default=CASES)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=BENCH.parent / "benchmark-results" / "unique36")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        checkpoint = resolve_checkpoint(args.checkpoint)
    except ValueError as error:
        parser.error(str(error))
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "viewport": [640, 400, 1], "temperature": .55, "action_slicing": "floor"}
    config = args.output / "conditions.json"
    if config.exists() and read(config) != meta:
        parser.error("Existing results use a different checkpoint. Pass a different --output directory.")
    write(config, meta)
    plan = read(BENCH / "plan.json")
    results_path = args.output / "summary.json"
    results = read(results_path) if results_path.exists() else {}
    for case in args.cases:
        results[case] = evaluate(args.output, checkpoint, case, plan, args.workers)
        write(results_path, results)
    print(results_path)


if __name__ == "__main__":
    main()
