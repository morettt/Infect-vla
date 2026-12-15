"""Sekiro V1 live runner. Starts disarmed. Only the control thread sends input."""
import argparse
import logging
from datetime import datetime
import ctypes as ct
from ctypes import wintypes as wt
from collections import deque
import json
from pathlib import Path
from queue import SimpleQueue
import sys
import threading
import time
import winsound

import av
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import pil_to_tensor
import win32gui
import win32api
import win32event
import winerror
from windows_capture import WindowsCapture

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "fine-tuning"), str(ROOT / "recording3d")]
from train_sekiro import Policy, KEYS, BINS, VISION, load_vision
from windows_input import matches_game, USER
from export import rejection

STEP = 100_000_000  # QPC nanoseconds
GAME = {"sekiro.exe"}
clock = time.perf_counter_ns
messages = SimpleQueue()


def log(text):
    messages.put(f"{datetime.now():%H:%M:%S.%f} {text}")


def describe(scores, actions, index):
    keys, dx, dy = actions[index]
    probs = " ".join(f"{k}={p:.2f}" for k, p in zip(KEYS, scores[index]))
    return (f"第{index+1}步 {probs} | 过阈值={'+'.join(sorted(keys)) or '无'} "
            f"鼠标=({dx},{dy})")


def write_logs():
    # A paused terminal must never block the input/release loop.
    while True:
        message = messages.get()
        if message is None:
            return
        if isinstance(message, int):
            try:
                winsound.Beep(message, 140)
            except RuntimeError:
                pass
        else:
            logging.info(message)


class Predictor:
    def __init__(self, config):
        state = torch.load(ROOT / config["checkpoint"], map_location="cpu", weights_only=True)
        cfg = state["config"]
        if (cfg["keys"], cfg["bins"], cfg["vision"]) != (KEYS, BINS, VISION):
            raise ValueError("Not a compatible Sekiro V1 checkpoint")
        self.model = Policy()
        self.model.load_state_dict(state["ema"])
        self.model.cuda().eval()
        self.vit = load_vision("cuda")
        self.mean = torch.tensor([.485, .456, .406], device="cuda")[:, None, None]
        self.std = torch.tensor([.229, .224, .225], device="cuda")[:, None, None]
        self.thresholds = config["thresholds"]
        if set(self.thresholds) != set(KEYS) or not all(0 <= v <= 1 for v in self.thresholds.values()):
            raise ValueError("Expected one threshold in [0,1] per key")
        self.disable_middle = config.get("disable_middle", True)
        self.mouse_decode = config.get("mouse_decode", "argmax")
        if self.mouse_decode not in ("argmax", "mean"):
            raise ValueError("mouse_decode must be argmax or mean")
        self.centers = [torch.tensor(b, device="cuda", dtype=torch.float32) for b in BINS]

    def decode(self, logits, axis):
        centers = self.centers[axis]
        if self.mouse_decode == "mean":
            return (logits.softmax(-1) @ centers).round().int().tolist()
        return centers[logits.argmax(-1)].int().tolist()

    @torch.inference_mode()
    def encode(self, image):
        x = pil_to_tensor(image.resize((448, 448), Image.Resampling.BICUBIC)).cuda()
        x = ((x.float()/255 - self.mean)/self.std).unsqueeze(0)
        with torch.autocast("cuda", dtype=torch.float16):
            tokens = torch.cat([self.vit.class_token, self.vit._process_input(x)], 1)
            z = self.vit.encoder(tokens)
            grid = z[:, 1:].transpose(1, 2).reshape(1, 768, 28, 28)
            spatial = F.avg_pool2d(grid, 7).flatten(2).transpose(1, 2)
            return torch.cat([z[:, :1], spatial], 1).half()

    @torch.inference_mode()
    def predict(self, views):
        logits, x, y = self.model(torch.stack(list(views), 1))
        if not torch.cat([logits, x, y], -1).isfinite().all():
            raise ValueError("Nonfinite model output")
        result = []
        probabilities = logits[0].sigmoid().tolist()
        for scores, dx, dy in zip(probabilities, self.decode(x[0], 0),
                                  self.decode(y[0], 1)):
            keys = {k for k, p in zip(KEYS, scores) if p >= self.thresholds[k]}
            if self.disable_middle:
                keys.discard("MouseMiddle")
            result.append((keys, dx, dy))
        return result, probabilities


class Mouse(ct.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("data", wt.DWORD),
                ("flags", wt.DWORD), ("time", wt.DWORD), ("extra", ct.c_size_t)]


class Keyboard(ct.Structure):
    _fields_ = [("vk", wt.WORD), ("scan", wt.WORD), ("flags", wt.DWORD),
                ("time", wt.DWORD), ("extra", ct.c_size_t)]


class Payload(ct.Union):
    _fields_ = [("mouse", Mouse), ("keyboard", Keyboard)]


class Input(ct.Structure):
    _fields_ = [("kind", wt.DWORD), ("payload", Payload)]


USER.SendInput.argtypes = [wt.UINT, ct.POINTER(Input), ct.c_int]
USER.SendInput.restype = wt.UINT
BUTTONS = {"MouseLeft": 2, "MouseRight": 8, "MouseMiddle": 32}
SCANS = {"W": 0x11, "A": 0x1e, "S": 0x1f, "D": 0x20, "Space": 0x39,
         "LeftShift": 0x2a, "R": 0x13}


def send(event):
    if USER.SendInput(1, ct.byref(event), ct.sizeof(event)) != 1:
        raise OSError("SendInput failed. Check game and runner privileges.")


def key_event(key, down):
    if key in BUTTONS:
        return Input(0, Payload(mouse=Mouse(flags=BUTTONS[key] << int(not down))))
    return Input(1, Payload(keyboard=Keyboard(scan=SCANS[key], flags=8 if down else 10)))


class Controls:
    def __init__(self):
        self.held = set()

    def release(self, keep=frozenset()):
        failed = []
        for key in self.held - keep:
            try:
                send(key_event(key, False))
                self.held.remove(key)
            except OSError:
                failed.append(key)
        if failed:
            raise OSError(f"Could not release {failed}")

    def apply(self, hwnd, keys):
        self.release(keys)
        for key in keys - self.held:
            if win32gui.GetForegroundWindow() != hwnd:
                return
            self.held.add(key)
            send(key_event(key, True))


class Stream:
    def __init__(self, hwnd, predictor):
        self.hwnd = hwnd
        self.predictor = predictor
        self.frames = deque(maxlen=5)
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.plan = None
        self.error = None
        self.origin = clock()
        self.last = -1
        self.worker = threading.Thread(target=self.infer, daemon=True)
        capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False)

        @capture.event
        def on_frame_arrived(frame, _control):
            try:
                stamp = frame.timespan * 100
                if self.stop.is_set():
                    return
                if abs(clock() - stamp) > 5_000_000_000:
                    raise RuntimeError("WGC clock mismatch")
                slot = (stamp - self.origin) // STEP
                if slot <= self.last:
                    return
                self.last = slot
                self.frames.append((slot, stamp, frame.frame_buffer.copy()))
                self.ready.set()
            except Exception as exc:
                self.error = exc

        @capture.event
        def on_closed():
            self.error = RuntimeError("Capture closed")

        self.control = capture.start_free_threaded()
        self.worker.start()

    def close(self):
        self.stop.set()
        self.ready.set()
        if not self.control.is_finished():
            self.control.stop()
        self.worker.join(timeout=2)

    def infer(self):
        cache = {}
        latencies = deque(maxlen=100)
        try:
            while not self.stop.is_set():
                self.ready.wait()
                self.ready.clear()
                if self.stop.is_set():
                    return
                frames = list(self.frames)
                if not frames:
                    continue
                slot, stamp, _ = frames[-1]
                started = clock()
                cache = {i: cache[i] for i, _, _ in frames if i in cache}
                for i, _, pixels in frames:
                    if i in cache:
                        continue
                    h, w = pixels.shape[:2]
                    if (w < 320 or h < 180) and self.plan is None:
                        continue
                    if w < 320 or h < 180:
                        raise RuntimeError("Invalid game frame size")
                    image = av.VideoFrame.from_ndarray(pixels, format="bgra").reformat(
                        width=854, height=480, format="rgb24").to_image()
                    if rejection(image, (854, 480)):
                        if self.plan is None:
                            continue
                        raise RuntimeError("Black/white game frame")
                    cache[i] = self.predictor.encode(image)
                if len(cache) < 5 or slot - frames[0][0] != 4:
                    continue
                actions, scores = self.predictor.predict([cache[i] for i, _, _ in frames])
                end = clock()
                latency = (end-started)/1e6
                latencies.append(latency)
                self.plan = (stamp, actions, scores, slot)
                if win32gui.GetForegroundWindow() != self.hwnd:
                    log(f"[后台推理 #{slot} 不发送操作] {describe(scores, actions, 0)}")
                p50, p95 = np.percentile(latencies, [50, 95])
                log(f"[推理 #{slot}] infer={latency:.1f}ms P50={p50:.1f} P95={p95:.1f} "
                             f"frame-to-plan={(end-stamp)/1e6:.1f}ms skip={(end-stamp)//STEP}")
        except Exception as exc:
            self.error = exc


def select_step(plan, now):
    if plan is None:
        return None
    stamp, actions = plan[:2]
    index = (now-stamp)//STEP
    if 0 <= index < len(actions):
        return actions[index]
    return None


class Scheduler:
    def __init__(self):
        self.tick = 0
        self.move = None
        self.idle_since = None

    def update(self, stream, controls, now):
        plan = stream.plan
        action = select_step(plan, now)
        if action is None:
            if plan is not None and now >= plan[0]:
                raise RuntimeError("Action queue expired")
            return
        if now >= self.tick:
            keys, dx, dy = action
            if not self.tick:
                messages.put(1100)
                log("AI 已接管 | Tab+O 暂停 | F10 退出")
            if keys or dx or dy:
                self.idle_since = None
            elif self.idle_since is None:
                self.idle_since = now
            elif now - self.idle_since >= 1_000_000_000:
                log("AI 正在推理，最近 1 秒模型没有输出动作")
                self.idle_since = now
            stamp, actions, scores, slot = plan
            log(f"[模型 #{slot}] {describe(scores, actions, (now-stamp)//STEP)}")
            before = controls.held.copy()
            controls.apply(stream.hwnd, keys)
            self.tick = self.tick + STEP if 0 < self.tick <= now < self.tick + STEP else now + STEP
            self.move = (now, dx, dy, 0, 0)
            log(f"[执行 #{slot}] 按下={'+'.join(sorted(controls.held-before)) or '-'} "
                f"松开={'+'.join(sorted(before-controls.held)) or '-'} "
                f"当前按住={'+'.join(sorted(controls.held)) or '无'}")
        start, dx, dy, sent_x, sent_y = self.move
        fraction = min(1., (now-start+10_000_000)/STEP)
        x, y = round(fraction*dx), round(fraction*dy)
        if (x,y) != (sent_x,sent_y) and win32gui.GetForegroundWindow() == stream.hwnd:
            send(Input(0, Payload(mouse=Mouse(dx=x-sent_x, dy=y-sent_y, flags=1))))
            self.move = start, dx, dy, x, y
            if (x, y) == (dx, dy):
                log(f"[鼠标] 已发送相对位移 ({x},{y})")


def toggle_down():
    # Tab is not a Windows RegisterHotKey modifier.
    return bool(USER.GetAsyncKeyState(0x09) & USER.GetAsyncKeyState(ord("O")) & 0x8000)


def game_window():
    # Prefer the game render window, even if minimized or another app has focus.
    hwnd = win32gui.FindWindow("CSclass", "Sekiro")
    if matches_game(hwnd, GAME):
        return hwnd
    candidates = []

    def collect(h, _):
        if win32gui.IsWindowVisible(h) and matches_game(h, GAME):
            candidates.append(h)

    win32gui.EnumWindows(collect, None)
    return max(candidates, key=lambda h: win32gui.GetClientRect(h)[2], default=None)


def live(predictor):
    controls = Controls()
    stream = None
    target = None
    retry_at = 0
    msg = wt.MSG()

    def pause():
        nonlocal stream
        old, stream = stream, None
        try:
            controls.release()
        finally:
            if old:
                old.close()
        messages.put(440)
        log("已暂停 | Tab+O 继续 | F10 退出")

    try:
        held = toggle_down()
        log("[4/4] 就绪 | Tab+O 开始或暂停，不切换窗口 | F10 退出")
        while True:
            while USER.PeekMessageW(ct.byref(msg), None, 0, 0, 1):
                if msg.message == 0x12:
                    return
            if USER.GetAsyncKeyState(0x79) & 0x8000:
                return
            down = toggle_down()
            if down and not held:
                if stream or target:
                    target = None
                    pause()
                else:
                    target = game_window()
                    retry_at = 0
                    if target:
                        log(f"正在抓取《只狼》窗口 {target} | Tab+O 暂停")
                    else:
                        log("未找到 sekiro.exe 游戏窗口")
            held = down
            if target and clock() >= retry_at:
                if not win32gui.IsWindow(target) or not matches_game(target, GAME):
                    target = None
                    log("游戏窗口已关闭")
                else:
                    try:
                        stream = Stream(target, predictor)
                    except Exception as exc:
                        log(f"WGC 抓帧失败：{exc}，1 秒后重试")
                        retry_at = clock() + 1_000_000_000
                    else:
                        scheduler = Scheduler()
                        focused = False
                        fresh_after = 0
                        target = None
                        log("已启动抓屏，采集首组 5 帧")
            if stream:
                last_frame = stream.frames[-1][1] if stream.frames else stream.origin
                if clock() - last_frame > 2_000_000_000:
                    stream.error = RuntimeError("WGC 连续 2 秒未返回新画面")
                elif stream.plan is None and clock() - stream.origin > 5_000_000_000:
                    stream.error = RuntimeError("未获取连续 5 帧有效游戏画面")
                if stream.error:
                    controls.release()
                    target = stream.hwnd
                    log(f"{stream.error}，正在重新抓帧")
                    stream.close()
                    stream = None
                    retry_at = clock() + 1_000_000_000
                elif win32gui.GetForegroundWindow() != stream.hwnd:
                    if focused:
                        controls.release()
                        focused = False
                        scheduler = Scheduler()
                        log("已松键，后台推理中，不发送操作")
                elif not focused:
                    focused = True
                    fresh_after = clock()
                elif stream.plan is None or stream.plan[0] < fresh_after:
                    pass
                else:
                    try:
                        scheduler.update(stream, controls, clock())
                    except RuntimeError as exc:
                        controls.release()
                        stream.error = exc
            time.sleep(.002)
    finally:
        pause()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_suffix(".json"))
    parser.add_argument("--offline", type=Path, help="Check five recorded JPGs without input or capture")
    args = parser.parse_args()
    if not args.offline:
        # Keep this handle alive for the entire run, including GPU warmup.
        instance = win32event.CreateMutex(None, False, r"Local\InfectVLA_SekiroLive")
        if win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS:
            print("接管程序已在运行，无需重复启动。Tab+O 切换，F10 退出。", flush=True)
            time.sleep(2)
            return
    USER.SetProcessDpiAwarenessContext(ct.c_void_p(-4))
    torch.set_num_threads(4)
    folder = ROOT / "sekiro-logs"
    folder.mkdir(exist_ok=True)
    mode = "offline" if args.offline else "live"
    path = folder / f"{mode}-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True,
                        handlers=[logging.FileHandler(path, encoding="utf8"), logging.StreamHandler(sys.stdout)])
    writer = threading.Thread(target=write_logs, daemon=True)
    writer.start()
    try:
        run(args, path)
    except Exception:
        import traceback
        log(traceback.format_exc())
        raise
    finally:
        messages.put(None)
        writer.join(timeout=3)


def run(args, path):
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    log(f"日志 {path}")
    log(f"[3/4] 加载 {config['checkpoint']} 和 ViT | GPU {torch.cuda.get_device_name()}")
    log(f"阈值 {config['thresholds']} | 禁用中键={config['disable_middle']} | 鼠标解码={config['mouse_decode']}")
    predictor = Predictor(config)
    if args.offline:
        with (args.offline/"samples.jsonl").open(encoding="utf8") as rows:
            samples = [json.loads(next(rows)) for _ in range(5)]
        views = []
        for row in samples:
            with Image.open(args.offline/row["image"]) as image:
                views.append(predictor.encode(image.convert("RGB")))
        actions, scores = predictor.predict(views)
        log("[4/4] 离线模型预测，不发送操作")
        for i in range(6):
            log(describe(scores, actions, i))
        return
    # Warm up CUDA before any hotkeys are armed.
    feature = predictor.encode(Image.new("RGB", (854, 480)))
    predictor.predict([feature]*5)
    live(predictor)


if __name__ == "__main__":
    main()
