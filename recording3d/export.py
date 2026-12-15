"""Export screenshots and six-part keyboard/mouse labels from a 3D recording."""

import argparse
from collections import deque
import json
from pathlib import Path

import av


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
            keys.append(sorted(pressed))
            mouse_deltas.append([dx, dy])
            wheels.append(wheel)
        return {"mouse_deltas": mouse_deltas, "wheels": wheels, "keys": keys}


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
    parser.add_argument("--interval-ms", type=int, default=300)
    parser.add_argument("--action-ms", type=int, default=600)
    args = parser.parse_args()
    if args.interval_ms <= 0 or args.action_ms <= 0:
        parser.error("Screenshot interval and action duration must be positive")
    output = args.output or args.session / "training"
    count = export(args.session, output, args.interval_ms, args.action_ms)
    print(f"已导出 {count} 条样本。{output}")


if __name__ == "__main__":
    main()
