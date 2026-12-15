"""Export screenshots and six-part keyboard/mouse labels from a 3D recording."""

import argparse
from collections import Counter, deque
import json
from pathlib import Path

import av
from PIL import Image, ImageStat


SYSTEM_KEYS = {"Alt", "LeftAlt", "RightAlt", "Tab", "Win", "LeftWin", "RightWin"}
HOTKEYS = {"I": {"Tab"}, "F8": {"Win", "LeftWin", "RightWin"},
           "F9": {"Win", "LeftWin", "RightWin"}, "F10": {"Win", "LeftWin", "RightWin"}}


def target_size(width, height):
    scale = min(1, 854 / width, 480 / height)
    return tuple(max(2, round(n * scale / 2) * 2) for n in (width, height))


def rejection(image, expected):
    if image.size != expected:
        return "size"
    stats = ImageStat.Stat(image.convert("L"))
    if stats.stddev[0] < 5:
        if stats.mean[0] < 5:
            return "black"
        if stats.mean[0] > 250:
            return "white"
    return None


def read_rows(stream):
    return (json.loads(line) for line in stream if line.strip())


class Actions:
    def __init__(self, events):
        self.events = iter(events)
        self.event = next(self.events, None)
        self.segment = None
        self.held = set()
        self.future = deque()

    def pop(self):
        event = self.event
        self.event = next(self.events, None)
        return event

    @staticmethod
    def state(held, event):
        kind = event["type"]
        if kind in (0, 4):
            held.add(event["key"] if kind == 0 else f'Mouse{event["mouseButton"]}')
        elif kind in (1, 5):
            held.discard(event["key"] if kind == 1 else f'Mouse{event["mouseButton"]}')

    def make(self, segment, start, duration):
        if self.segment != segment["id"]:
            self.segment = segment["id"]
            self.future.clear()
            self.held = set(segment["held_keys"])
            self.held.update(f"Mouse{button}" for button in segment["held_buttons"])
            while self.event is not None and self.event["segment"] < self.segment:
                self.pop()

        def before(boundary):
            return (self.event is not None and self.event["segment"] == self.segment
                    and self.event["at_us"] < boundary)

        while self.future and self.future[0]["at_us"] < start:
            self.state(self.held, self.future.popleft())
        while before(start):
            self.state(self.held, self.pop())
        while before(start + duration):
            self.future.append(self.pop())

        held = self.held.copy()
        events = iter(self.future)
        event = next(events, None)
        keys, mouse_deltas, wheels = [], [], []
        for i in range(6):
            dx = dy = wheel = 0
            cursor = start + duration * i // 6
            end = start + duration * (i + 1) // 6
            pressed = set()
            while event is not None and event["at_us"] < end:
                at = event["at_us"]
                if at > cursor:
                    pressed.update(held)
                cursor = at
                self.state(held, event)
                if event["type"] == 0:
                    pressed.add(event["key"])
                elif event["type"] == 4:
                    pressed.add(f'Mouse{event["mouseButton"]}')
                elif event["type"] == 3:
                    dx += event["mouseX"]
                    dy += event["mouseY"]
                elif event["type"] == 6:
                    wheel += event["mouseY"]
                event = next(events, None)
            if end > cursor:
                pressed.update(held)
            shortcuts = {key for key, modifiers in HOTKEYS.items() if pressed & modifiers}
            keys.append(sorted(pressed - SYSTEM_KEYS - shortcuts))
            mouse_deltas.append([dx, dy])
            wheels.append(wheel)
        return {"mouse_deltas": mouse_deltas, "wheels": wheels, "keys": keys}


def export_jpegs(source, session):
    """Split training runs without changing raw frame or event segment IDs."""
    with (source / "frames.jsonl").open(encoding="utf-8") as stream:
        frames = list(read_rows(stream))
    if len(frames) != session["frames"] or session["error"]:
        raise ValueError("Incomplete recording")
    sizes = Counter((f["source_width"], f["source_height"]) for f in frames)
    normal = sizes.most_common(1)[0][0] if sizes else None
    counts = Counter(black=0, white=0, size=0, samples=0, boundary=0)
    breaks = deque(session.get("size_breaks_us", []))
    pending = deque()
    run = -1
    previous = None
    tmp = source / "samples.jsonl.tmp"
    with (source / "macroEvents.jsonl").open(encoding="utf-8") as events, tmp.open("w", encoding="utf-8") as out:
        actions = Actions(read_rows(events))

        def flush(end):
            while pending:
                frame = pending.popleft()
                at = frame["at_us"]
                if at + 600_000 > end:
                    counts["boundary"] += 1
                    continue
                original = session["segments"][frame["segment"]]
                row = {"image": frame["image"], "at_us": at, "segment": run,
                       "source_segment": original["id"], "duration_ms": 600,
                       **actions.make(original, at, 600_000)}
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
                counts["samples"] += 1

        for frame in frames:
            sid, at = frame["segment"], frame["at_us"]
            if previous is not None and previous != sid:
                end = session["segments"][previous]["end_us"]
                flush(min(end, breaks[0]) if breaks else end)
            previous = sid
            while breaks and breaks[0] <= at:
                flush(breaks.popleft())
            with Image.open(source / frame["image"]) as image:
                reason = rejection(image, target_size(*normal))
                if (frame["source_width"], frame["source_height"]) != normal:
                    reason = "size"
            if reason:
                counts[reason] += 1
                flush(at)
                continue
            if not pending:
                run += 1
            pending.append(frame)
        if pending:
            end = session["segments"][previous]["end_us"]
            flush(min(end, breaks[0]) if breaks else end)
    tmp.replace(source / "samples.jsonl")
    return counts


def export(source, output, interval_ms=300, action_ms=600):
    session = json.loads((source / "session.json").read_text(encoding="utf-8"))
    if session["format"] != "infect-vla-3d-v1" or session["error"] or not session["frames"]:
        raise ValueError("Select a completed 3D recording with at least one frame")
    output.mkdir()
    (output / "images").mkdir()
    count = 0
    period = interval_ms * 1000
    duration = action_ms * 1000
    origin = next_at = 0
    prior_segment = None
    with (
        (source / "frames.jsonl").open(encoding="utf-8") as times,
        (source / "macroEvents.jsonl").open(encoding="utf-8") as events,
        (output / "samples.jsonl").open("w", encoding="utf-8") as labels,
        av.open(str(source / "gameplay.mp4")) as video,
    ):
        actions = Actions(read_rows(events))
        for frame, entry in zip(video.decode(video=0), read_rows(times), strict=True):
            segment = session["segments"][entry["segment"]]
            at = entry["at_us"]
            if prior_segment != segment["id"]:
                prior_segment = segment["id"]
                origin = next_at = at
            if at < next_at or at + duration > segment["end_us"]:
                continue
            path = f"images/{count:08d}.jpg"
            frame.to_image().save(output / path, quality=90)
            row = {"image": path, "at_us": at, "segment": segment["id"], "duration_ms": action_ms,
                   **actions.make(segment, at, duration)}
            labels.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            next_at = origin + ((at - origin) // period + 1) * period
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--interval-ms", type=int)
    parser.add_argument("--action-ms", type=int, default=600)
    args = parser.parse_args()
    session = json.loads((args.session / "session.json").read_text(encoding="utf-8"))
    if session["format"].startswith("infect-vla-3d-jpeg-"):
        if args.output or args.interval_ms is not None or args.action_ms != 600:
            parser.error("JPEG sessions export in place with 600 ms actions")
        print(dict(export_jpegs(args.session, session)))
        return
    if args.interval_ms is None:
        args.interval_ms = 300
    if args.interval_ms <= 0 or args.action_ms <= 0:
        parser.error("Screenshot interval and action duration must be positive")
    output = args.output or args.session / "training"
    count = export(args.session, output, args.interval_ms, args.action_ms)
    print(f"已导出 {count} 条样本。{output}")


if __name__ == "__main__":
    main()
