"""Record a foreground game window and its native keyboard/mouse input."""

import argparse
from border import RecordingBorder
from datetime import datetime
from export import Actions, read_rows
import json
from pathlib import Path
from queue import Full, Queue
from threading import Thread
from collections import deque
import shutil
import win32api

import av
from windows_capture import WindowsCapture
import win32gui

from windows_input import (BUTTONS, KEYS, VK_TAB, RawInput, foreground_game, initial_buttons,
                           now_us, wait_for_input)


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "train-data-storage-folder-3d"


def write_row(stream, data):
    stream.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")


class ImageWriter:
    def __init__(self, folder):
        self.folder = folder
        self.queue = Queue(maxsize=128)
        self.error = None
        self.count = 0
        self.dropped = 0
        self.thread = Thread(target=self.run)
        self.thread.start()

    def enqueue(self, stamp, segment, picture):
        if self.queue.full():
            self.dropped += 1
            return
        self.queue.put_nowait((stamp, segment, picture.copy()))

    def run(self):
        try:
            images = self.folder / "images"
            images.mkdir()
            with (self.folder / "frames.jsonl").open("w", encoding="utf-8") as frames:
                while (item := self.queue.get()) is not None:
                    stamp, segment, pixels = item
                    height, width = pixels.shape[:2]
                    scale = min(1, 854 / width, 480 / height)
                    path = f"images/{self.count:08d}.jpg"
                    frame = av.VideoFrame.from_ndarray(pixels, format="bgra")
                    frame.reformat(width=max(2, round(width * scale / 2) * 2), height=max(2, round(height * scale / 2) * 2),
                                   format="rgb24").to_image().save(self.folder / path, quality=90)
                    write_row(frames, {"frame": self.count, "image": path, "at_us": stamp,
                                       "segment": segment, "source_width": width, "source_height": height})
                    self.count += 1
        except Exception as exc:
            self.error = exc

    def finish(self):
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=.1)
            except Full:
                continue
            break
        self.thread.join()


def save_labels(folder, segments):
    count = 0
    with (
        (folder / "frames.jsonl").open(encoding="utf-8") as frames,
        (folder / "macroEvents.jsonl").open(encoding="utf-8") as events,
        (folder / "samples.jsonl").open("w", encoding="utf-8") as labels,
    ):
        actions = Actions(event for event in read_rows(events)
                          if not (event.get("keyCode") == VK_TAB and
                                  event["at_us"] >= segments[event["segment"]].get("stop_tab_us", float("inf"))))
        for frame in read_rows(frames):
            segment = segments[frame["segment"]]
            at = frame["at_us"]
            if at + 600_000 > segment["end_us"]:
                continue
            write_row(labels, {"image": frame["image"], "at_us": at, "segment": segment["id"],
                               "duration_ms": 600, **actions.make(segment, at, 600_000)})
            count += 1
    return count


class Recording:
    def __init__(self, folder, hwnd, interval_ms):
        self.hwnd = hwnd
        self.interval_ms = interval_ms
        capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False)
        self.folder = folder
        self.start = now_us()
        self.segments = []
        self.active = None
        self.keys, self.buttons = set(), set()
        self.bucket = (-1, -1)
        self.last_stamp = -1
        self.closed = False
        self.writer = ImageWriter(folder)
        self.events = (folder / "macroEvents.jsonl").open("w", encoding="utf-8")
        self.cursor = (folder / "mouseMoveToMacroEvents.jsonl").open("w", encoding="utf-8")

        @capture.event
        def on_frame_arrived(frame, _control):
            segment = self.active
            if segment is None or win32gui.GetForegroundWindow() != self.hwnd:
                return
            captured = frame.timespan // 10
            # WGC provides QPC in 100 ns units, while perf_counter_ns uses the same clock.
            if abs(now_us() - captured) > 5_000_000:
                self.writer.error = RuntimeError("Game capture timestamps do not match the input clock")
                return
            stamp = captured - self.start
            bucket = (stamp - segment["start_us"]) // (interval_ms * 1000)
            if stamp < segment["start_us"] or stamp <= self.last_stamp or (segment["id"], bucket) <= self.bucket:
                return
            self.last_stamp, self.bucket = stamp, (segment["id"], bucket)
            self.writer.enqueue(stamp, segment["id"], frame.frame_buffer)

        @capture.event
        def on_closed():
            self.closed = True

        try:
            self.control = capture.start_free_threaded()
        except Exception:
            self.events.close()
            self.cursor.close()
            self.writer.finish()
            raise

    def begin(self, ignored_keys):
        self.keys, self.buttons = initial_buttons()
        self.keys.difference_update(ignored_keys)
        self.tab_start = None
        segment = {"id": len(self.segments), "start_us": now_us() - self.start,
                   "held_keys": [KEYS[key] for key in sorted(self.keys)],
                   "held_buttons": sorted(self.buttons)}
        self.segments.append(segment)
        self.active = segment

    def pause(self):
        segment = self.active
        if segment is not None:
            self.active = None
            segment["end_us"] = now_us() - self.start

    def row(self, at, kind, **fields):
        stamp = at - self.start
        return {"type": kind, "time": stamp / 1000, "at_us": stamp,
                "segment": self.active["id"], **fields}

    def key(self, at, vk, pressed):
        if (vk in self.keys) == pressed:
            return
        if pressed:
            self.keys.add(vk)
            if vk == VK_TAB:
                self.tab_start = at - self.start
        else:
            self.keys.discard(vk)
        write_row(self.events, self.row(at, 0 if pressed else 1, keyCode=vk, key=KEYS[vk]))

    def mouse(self, at, raw, position):
        flags = raw.buttons & 0xFFFF
        x, y = position
        wx, wy = position
        coords = {"mouseX": x, "mouseY": y, "windowX": wx, "windowY": wy}
        if raw.dx or raw.dy:
            write_row(self.cursor, self.row(at, 2, **coords))
            if not raw.flags & 1:
                write_row(self.events, self.row(at, 3, mouseX=raw.dx, mouseY=raw.dy))
        for down_flag, (name, _vk) in BUTTONS.items():
            if flags & down_flag and name not in self.buttons:
                self.buttons.add(name)
                write_row(self.events, self.row(at, 4, mouseButton=name, **coords))
            if flags & (down_flag << 1) and name in self.buttons:
                self.buttons.remove(name)
                write_row(self.events, self.row(at, 5, mouseButton=name, **coords))
        if flags & 0x0400:
            delta = ((raw.buttons >> 16) ^ 0x8000) - 0x8000
            write_row(self.events, self.row(at, 6, mouseY=delta))

    def finish(self, discard=False):
        self.pause()
        try:
            if not self.control.is_finished():
                self.control.stop()
        finally:
            self.writer.finish()
            self.events.close()
            self.cursor.close()
            if discard:
                # Only remove this session's newly created directory after all handles close.
                shutil.rmtree(self.folder)
                print("已作废当前整次录制。", flush=True)
        if discard:
            return
        saved, dropped = self.writer.count, self.writer.dropped
        print(f"采集 {saved + dropped} 帧，保存 {saved} 帧，队列丢帧 {dropped}。", flush=True)
        metadata = {"format": "infect-vla-3d-jpeg-v3", "window_hwnd": self.hwnd,
                    "interval_ms": self.interval_ms, "frames": saved, "dropped_frames": dropped,
                    "segments": self.segments,
                    "error": str(self.writer.error) if self.writer.error else None}
        (self.folder / "session.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
        if not self.writer.error:
            count = save_labels(self.folder, self.segments)
            print(f"已保存 {count} 条标签。 {self.folder}", flush=True)


class Recorder:
    def __init__(self, output, allowed, interval_ms):
        self.allowed = allowed
        self.interval_ms = interval_ms
        self.manual_pause = False
        self.output = output
        self.border = RecordingBorder()
        self.session = None
        self.running = True
        self.commands = deque()

    def hotkey(self, command):
        session = self.session
        if command == 1 and session and session.active is not None and VK_TAB in session.keys:
            # Keep the raw log intact but omit the final shortcut from training labels.
            if session.tab_start is not None:
                session.active["stop_tab_us"] = session.tab_start
        self.commands.append(command)

    def accept_input(self):
        session = self.session
        return (session is not None and session.active is not None
                and win32gui.GetForegroundWindow() == session.hwnd)

    def key(self, *event):
        self.session.key(*event)

    def mouse(self, *event):
        self.session.mouse(*event)

    def stop(self, discard=False):
        if self.session is not None:
            session, self.session = self.session, None
            session.pause()
            try:
                self.border.hide()
            finally:
                session.finish(discard)
            if session.writer.error:
                print(f"录制错误：{session.writer.error}", flush=True)

    def start(self):
        hwnd = foreground_game(self.allowed)
        if not hwnd:
            print("请切回白名单游戏再按 Tab+I。", flush=True)
            return
        folder = self.output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder.mkdir(parents=True)
        self.manual_pause = False
        self.session = Recording(folder, hwnd, self.interval_ms)

    def poll(self, ignored_keys):
        while self.commands:
            command = self.commands.popleft()
            if command == 2:
                self.running = False
                return
            if command == 1:
                if self.session:
                    self.stop()
                else:
                    self.start()
            elif command == 3 and self.session:
                self.manual_pause = not self.manual_pause
            elif command == 4:
                self.stop(discard=True)

        session = self.session
        if not session:
            return
        if session.closed or session.control.is_finished() or session.writer.error:
            self.stop()
            return
        if self.manual_pause or win32gui.GetForegroundWindow() != session.hwnd:
            if session.active is not None:
                session.pause()
                self.border.hide()
                print("已暂停", flush=True)
        elif session.active is None and foreground_game(self.allowed) == session.hwnd:
            session.begin(ignored_keys)
            try:
                monitor = win32api.MonitorFromWindow(session.hwnd, 2)
                index = next(i for i, item in enumerate(win32api.EnumDisplayMonitors(), 1)
                             if int(item[0]) == int(monitor))
                self.border.show(index)
            except (OSError, win32gui.error, IndexError, StopIteration) as exc:
                print(f"红框不可用，继续录制：{exc}", flush=True)
            print(f"录制中，段号 {session.active['id']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--allow-process", action="append", metavar="EXE")
    args = parser.parse_args()
    if args.interval_ms <= 0:
        parser.error("--interval-ms must be positive")
    allowed = {name.casefold() for name in (args.allow_process or ["sekiro.exe"])}
    recorder = Recorder(args.output.resolve(), allowed, args.interval_ms)
    raw = RawInput(recorder)
    print("Tab+I: start/save | Win+F8: pause/resume | Win+F9: discard clip | Win+F10: save/exit", flush=True)
    print(f"数据目录 {args.output.resolve()}", flush=True)
    try:
        while recorder.running:
            # PumpWaitingMessages drains all queued messages, including WM_INPUT.
            if win32gui.PumpWaitingMessages():
                break
            if raw.error:
                raise raw.error
            recorder.poll(raw.consumed)
            if recorder.running:
                wait_for_input()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            recorder.stop()
        finally:
            raw.close()


if __name__ == "__main__":
    main()
