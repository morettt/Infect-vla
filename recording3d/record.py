"""Record one foreground Windows game window and its native keyboard/mouse input."""

import argparse
import ctypes
from datetime import datetime
from export import Actions, read_rows
import json
from pathlib import Path
from queue import Full, Queue
from threading import Thread
from time import sleep

import av
from windows_capture import WindowsCapture
import win32gui

from windows_input import BUTTONS, KEYS, RawInput, initial_buttons, now_us


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "train-data-storage-folder-3d"
INTERVAL_US = 300_000


def write_row(stream, data):
    stream.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")


class ImageWriter:
    def __init__(self, folder):
        self.folder = folder
        self.queue = Queue(maxsize=8)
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
        actions = Actions(read_rows(events))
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
    def __init__(self, hwnd, folder):
        self.hwnd, self.folder = hwnd, folder
        self.title = win32gui.GetWindowText(hwnd)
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
        capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False)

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
            bucket = (stamp - segment["start_us"]) // INTERVAL_US
            if stamp < segment["start_us"] or stamp <= self.last_stamp or (segment["id"], bucket) <= self.bucket:
                return
            self.last_stamp, self.bucket = stamp, (segment["id"], bucket)
            self.writer.enqueue(stamp, segment["id"], frame.frame_buffer)

        @capture.event
        def on_closed():
            self.closed = True

        try:
            self.focus()
            self.control = capture.start_free_threaded()
        except Exception:
            self.events.close()
            self.cursor.close()
            self.writer.finish()
            raise

    def focus(self):
        focused = win32gui.GetForegroundWindow() == self.hwnd and not win32gui.IsIconic(self.hwnd)
        if focused and self.active is None:
            self.keys, self.buttons = initial_buttons()
            segment = {"id": len(self.segments), "start_us": now_us() - self.start,
                       "held_keys": [KEYS[key] for key in sorted(self.keys)],
                       "held_buttons": sorted(self.buttons)}
            self.segments.append(segment)
            self.active = segment
        elif not focused and self.active is not None:
            self.pause()
        return focused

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
        else:
            self.keys.discard(vk)
        write_row(self.events, self.row(at, 0 if pressed else 1, keyCode=vk, key=KEYS[vk]))

    def mouse(self, at, raw, position):
        flags = raw.buttons & 0xFFFF
        x, y = position
        wx, wy = win32gui.ScreenToClient(self.hwnd, position)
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

    def finish(self):
        self.pause()
        try:
            if not self.control.is_finished():
                self.control.stop()
        finally:
            self.writer.finish()
            self.events.close()
            self.cursor.close()
            metadata = {"format": "infect-vla-3d-jpeg-v2", "title": self.title, "interval_ms": 300,
                        "frames": self.writer.count, "dropped_frames": self.writer.dropped,
                        "segments": self.segments,
                        "error": str(self.writer.error) if self.writer.error else None}
            (self.folder / "session.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
            if not self.writer.error:
                count = save_labels(self.folder, self.segments)
                print(f"已保存 {self.writer.count} 张 JPG，{count} 条标签，丢帧 {self.writer.dropped}。 {self.folder}", flush=True)



class Recorder:
    def __init__(self, output):
        self.output = output
        self.session = None
        self.running = True
        self.command = None

    def hotkey(self, command):
        self.command = command

    def accept_input(self):
        return self.session is not None and self.session.focus()

    def key(self, *event):
        self.session.key(*event)

    def mouse(self, *event):
        self.session.mouse(*event)

    def stop(self):
        if self.session is not None:
            session, self.session = self.session, None
            session.finish()
            if session.writer.error:
                print(f"录制错误：{session.writer.error}", flush=True)

    def poll(self):
        command, self.command = self.command, None
        if command == 2:
            self.running = False
        elif command == 1:
            if self.session is not None:
                self.stop()
            else:
                hwnd = win32gui.GetForegroundWindow()
                title = win32gui.GetWindowText(hwnd) if hwnd else ""
                if not title or win32gui.GetClassName(hwnd) in ("ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS", "PseudoConsoleWindow"):
                    print("请切到要录制的游戏窗口，再按 Ctrl+I。", flush=True)
                    return
                folder = self.output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                folder.mkdir(parents=True)
                self.session = Recording(hwnd, folder)
                print(f"正在录制 {title}。切出游戏会暂停。", flush=True)
        if self.session is not None:
            if self.session.closed or self.session.control.is_finished() or self.session.writer.error:
                self.stop()
            else:
                self.session.focus()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    recorder = Recorder(args.output)
    raw = RawInput(recorder)
    print("切到游戏窗口，按 Ctrl+I 开始或停止录制。Win+F10 退出。", flush=True)
    console = ctypes.windll.kernel32.GetConsoleWindow()
    if console and console == win32gui.GetForegroundWindow():
        win32gui.ShowWindow(console, 6)
    print(f"数据目录 {args.output.resolve()}", flush=True)
    try:
        while recorder.running:
            if win32gui.PumpWaitingMessages():
                break
            if raw.error:
                raise raw.error
            recorder.poll()
            sleep(.004)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            recorder.stop()
        finally:
            raw.close()


if __name__ == "__main__":
    main()
