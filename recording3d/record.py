"""Record one foreground Windows game window and its native keyboard/mouse input."""

import argparse
from datetime import datetime
from fractions import Fraction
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
TIME_BASE = Fraction(1, 1_000_000)


def write_row(stream, data):
    stream.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")


class VideoWriter:
    def __init__(self, folder, fps):
        self.folder = folder
        self.fps = fps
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
            with av.open(str(self.folder / "gameplay.mp4"), "w") as video, (
                    self.folder / "frames.jsonl").open("w", encoding="utf-8") as frames:
                stream = None
                while (item := self.queue.get()) is not None:
                    stamp, segment, pixels = item
                    height, width = pixels.shape[:2]
                    if stream is None:
                        scale = min(1, 854 / width, 480 / height)
                        width_out = max(2, min(width // 2, round(width * scale / 2)) * 2)
                        height_out = max(2, min(height // 2, round(height * scale / 2)) * 2)
                        stream = video.add_stream("libx264", rate=self.fps)
                        stream.width, stream.height = width_out, height_out
                        stream.pix_fmt = "yuv420p"
                        stream.time_base = TIME_BASE
                        stream.codec_context.time_base = TIME_BASE
                        stream.options = {"preset": "ultrafast", "crf": "20", "tune": "zerolatency"}
                    frame = av.VideoFrame.from_ndarray(pixels, format="bgra")
                    frame = frame.reformat(width=stream.width, height=stream.height, format=stream.pix_fmt)
                    frame.pts, frame.time_base = stamp, TIME_BASE
                    for packet in stream.encode(frame):
                        video.mux(packet)
                    write_row(frames, {"frame": self.count, "at_us": stamp, "segment": segment,
                                       "source_width": width, "source_height": height})
                    self.count += 1
                if stream is not None:
                    for packet in stream.encode():
                        video.mux(packet)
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


class Recording:
    def __init__(self, hwnd, folder, fps):
        self.hwnd, self.folder, self.fps = hwnd, folder, fps
        self.title = win32gui.GetWindowText(hwnd)
        self.start = now_us()
        self.segments = []
        self.active = None
        self.keys, self.buttons = set(), set()
        self.bucket = -1
        self.last_stamp = -1
        self.closed = False
        self.video = VideoWriter(folder, fps)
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
                self.video.error = RuntimeError("Game capture timestamps do not match the input clock")
                return
            stamp = captured - self.start
            bucket = stamp * self.fps // 1_000_000
            if stamp < segment["start_us"] or stamp <= self.last_stamp or bucket <= self.bucket:
                return
            self.last_stamp, self.bucket = stamp, bucket
            self.video.enqueue(stamp, segment["id"], frame.frame_buffer)

        @capture.event
        def on_closed():
            self.closed = True

        try:
            self.focus()
            self.control = capture.start_free_threaded()
        except Exception:
            self.events.close()
            self.cursor.close()
            self.video.finish()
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
            self.video.finish()
            self.events.close()
            self.cursor.close()
            metadata = {"format": "infect-vla-3d-v1", "title": self.title, "target_fps": self.fps,
                        "frames": self.video.count, "dropped_frames": self.video.dropped,
                        "segments": self.segments,
                        "error": str(self.video.error) if self.video.error else None}
            (self.folder / "session.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
            print(f"已保存 {self.video.count} 张画面，编码丢帧 {self.video.dropped}。{self.folder}", flush=True)


class Recorder:
    def __init__(self, output, fps):
        self.output, self.fps = output, fps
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
            if session.video.error:
                print(f"录制错误：{session.video.error}", flush=True)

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
                if not title:
                    print("请切到要录制的游戏窗口，再按 Win+F9。", flush=True)
                    return
                folder = self.output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                folder.mkdir(parents=True)
                self.session = Recording(hwnd, folder, self.fps)
                print(f"正在录制 {title}。切出游戏会暂停。", flush=True)
        if self.session is not None:
            if self.session.closed or self.session.control.is_finished() or self.session.video.error:
                self.stop()
            else:
                self.session.focus()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fps", type=int, choices=(30, 60), default=60)
    args = parser.parse_args()
    recorder = Recorder(args.output, args.fps)
    raw = RawInput(recorder)
    print("切到游戏窗口，按 Win+F9 开始或停止录制。Win+F10 退出。", flush=True)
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
