"""Play Mossbound with a local 600 ms checkpoint and live game images."""
import argparse
import base64
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter, time_ns
import traceback
from urllib.parse import urlsplit
from uuid import UUID
import webbrowser

from model_files import resolve_checkpoint


ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
HOST = "127.0.0.1"
ACTION_NAMES = ("上", "下", "左", "右")
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/game.js": ("game.js", "text/javascript"), "/recording.js": ("recording.js", "text/javascript"),
          "/model-play-dt600.js": ("model-play-dt600.js", "text/javascript")}


def encode_screen(image):
    from PIL import Image

    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
    with BytesIO() as buf:
        image.convert("RGB").save(buf, format="JPEG", quality=80, optimize=True)
        return buf.getvalue()


def fallback_capture(screen_factory):
    from PIL import Image

    with screen_factory() as screen:
        before = time_ns()
        shot = screen.grab(screen.monitors[1])
        stamp = round((before + time_ns()) / 2_000_000)
    image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    return stamp, encode_screen(image)


def screen_factory_for(module):
    for name in ("MSS", "mss"):
        factory = getattr(module, name, None)
        if callable(factory):
            return factory
    raise ImportError("当前 Python 未找到可用的 mss 截图函数，请检查 mss 是否安装正确。")


def serve(checkpoint, device, *, browser_capture=False, map_seed=None, live_plan=None, public_origin=None):
    print("正在加载 PyTorch……", flush=True)
    import torch

    from predictor import Predictor, validate_history

    torch.set_num_threads(4)
    print(f"正在加载 {checkpoint.name} 和视觉编码器……", flush=True)
    predictor = Predictor(checkpoint, device=device)
    precision = {torch.float16: "FP16", torch.bfloat16: "BF16", torch.float32: "FP32"}[predictor.dtype]
    source = "浏览器游戏画面" if browser_capture else "Windows 屏幕截图"
    print(f"已加载第 {predictor.epoch} 轮权重（{predictor.device} / {precision}），使用{source}。F8 开关模型。", flush=True)
    screen = None
    if not browser_capture:
        import mss
        from fast_capture import FastScreenCapture

        screen_factory = screen_factory_for(mss)
        screen = FastScreenCapture(encode_screen, lambda: fallback_capture(screen_factory))
    sessions, lock = OrderedDict(), Lock()
    live_runs, result_lock = {}, Lock()
    if live_plan is not None:
        result_dir = ROOT / "benchmark-results"
        result_dir.mkdir(exist_ok=True)

    class GameHandler(BaseHTTPRequestHandler):
        def reply(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass

        def respond(self, status, value):
            self.reply(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json")

        def do_GET(self):
            if self.path not in ASSETS:
                self.respond(404, {"error": "Unknown game asset"})
                return
            name, content_type = ASSETS[self.path]
            body = (DIST / name).read_bytes()
            if self.path == "/":
                capture_mode = "browser" if browser_capture else "desktop"
                seed = "" if map_seed is None else str(map_seed)
                extra = ('<style>#game .stage {width:min(100vw,160dvh);height:auto;aspect-ratio:8/5}'
                         '#game canvas{position:absolute;inset:0}</style>') if browser_capture or live_plan else ""
                if live_plan is not None:
                    extra += '<script type="application/json" id="live-benchmark-plan">' + json.dumps(live_plan) + '</script>'
                extra += (f'<script defer src="model-play-dt600.js" data-capture="{capture_mode}"'
                          f' data-map-seed="{seed}"></script>')
                body = body.replace(b"</head>", extra.encode() + b"\n</head>", 1)
            self.reply(200, body, content_type)

        def do_POST(self):
            if self.headers.get("Origin") not in self.server.allowed_origins or self.path not in ("/capture", "/infer", "/live-result"):
                self.respond(403, {"error": "Request must come from the game address configured on the server"})
                return
            try:
                if self.path == "/live-result":
                    self.record_live_result()
                    return
                with lock:
                    if self.path == "/capture":
                        if screen is None:
                            self.respond(404, {"error": "Browser capture does not use desktop screenshots"})
                            return
                        started = perf_counter()
                        stamp, jpeg = screen()
                        result = {"at": stamp, "jpeg": base64.b64encode(jpeg).decode("ascii"),
                                  "capture_ms": (perf_counter() - started) * 1000}
                    else:
                        size = int(self.headers.get("Content-Length", "0"))
                        if not 0 < size <= 3_000_000:
                            raise ValueError("Invalid inference payload")
                        payload = json.loads(self.rfile.read(size))
                        session = UUID(payload["session"])
                        sequence = int(payload["sequence"])
                        times, history = payload["times"], payload["history"]
                        validate_history(times, history)
                        if sequence == 0:
                            print("收到首张截图，正在推理……", flush=True)
                        state = sessions.get(session, {}) if sequence else {}
                        frames = {stamp: state[stamp] for stamp in times[:-1]}
                        jpeg = base64.b64decode(payload["jpeg"], validate=True)
                        started = perf_counter()
                        frames[times[-1]] = predictor.encode(jpeg)
                        if predictor.device.type == "cuda":
                            torch.cuda.synchronize(predictor.device)
                        encoded_at = perf_counter()
                        masks = predictor.predict(list(frames.values()), times, history, session.int, sequence)
                        predicted_at = perf_counter()
                        prediction_delay_ms = max(0, time_ns() / 1_000_000 - times[-1])
                        displayed = " → ".join(
                            "+".join(name for i, name in enumerate(ACTION_NAMES) if mask & (1 << i)) or "等待"
                            for mask in masks
                        )
                        print(f"模型按键  {displayed}  |  延迟 {prediction_delay_ms:.0f} ms  |  {len(times)} 图  "
                              f"截图 {float(payload.get('capture_ms', 0)):.0f} ms  "
                              f"视觉 {(encoded_at - started) * 1000:.0f} ms  "
                              f"动作 {(predicted_at - encoded_at) * 1000:.0f} ms", flush=True)
                        sessions[session] = frames
                        sessions.move_to_end(session)
                        if len(sessions) > 32:
                            sessions.popitem(last=False)
                        result = {"epoch": predictor.epoch, "steps": masks, "step_ms": 100,
                                  "captured_at_ms": times[-1]}
                self.respond(200, result)
            except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
                print(f"Local inference failed: {error}", flush=True)
                self.respond(400, {"error": str(error)})

        def record_live_result(self):
            if live_plan is None:
                self.respond(404, {"error": "Live benchmark is not active"})
                return
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 4_096:
                raise ValueError("Invalid live benchmark result")
            row = json.loads(self.rfile.read(size))
            run_id = UUID(row.pop("run_id"))
            number = row["number"]
            if (type(number) is not int or not 1 <= number <= len(live_plan["trials"])
                    or row["seed"] != live_plan["trials"][number - 1]["seed"]
                    or not 0 <= row["score"] <= 100 or not 0 <= row["cleared"] <= 3
                    or row["outcome"] not in {"cleared", "pit", "collision", "time"}):
                raise ValueError("Result does not match the live benchmark plan")
            with result_lock:
                live_file, live_rows = live_runs.setdefault(run_id, (result_dir / f"live-6-{time_ns()}.json", []))
                if number > len(live_rows) + 1:
                    raise ValueError("Live benchmark trials must finish in order")
                if number > len(live_rows):
                    live_rows.append(row)
                    print(f"真机第 {number}/{len(live_plan['trials'])} 局  {row['score']:.2f} 分"
                          f"  过 {row['cleared']} 小关  {row['label']}", flush=True)
                summary = {
                    "played": len(live_rows), "mean_score": sum(r["score"] for r in live_rows) / len(live_rows),
                    "stages_cleared": sum(r["cleared"] for r in live_rows),
                    "full_clears": sum(r["outcome"] == "cleared" for r in live_rows),
                    "pit_deaths": sum(r["outcome"] == "pit" for r in live_rows),
                    "collision_deaths": sum(r["outcome"] == "collision" for r in live_rows),
                    "timeouts": sum(r["outcome"] == "time" for r in live_rows),
                }
                temporary = live_file.with_suffix(".tmp")
                capture_mode = "live_browser" if browser_capture else "live_desktop"
                temporary.write_text(json.dumps({"epoch": predictor.epoch, "mode": capture_mode,
                                                 "summary": summary, "trials": live_rows}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
                temporary.replace(live_file)
                if number == len(live_plan["trials"]):
                    print(f"真机实跑结束，{summary['played']} 局平均 {summary['mean_score']:.2f} 分。"
                          f"结果保存在 {live_file}", flush=True)
            self.respond(200, summary)

        def log_message(self, *_):
            pass

    try:
        if screen is not None:
            screen.prepare()
        bind_host = "0.0.0.0" if public_origin else HOST
        with ThreadingHTTPServer((bind_host, 6006), GameHandler) as server:
            server.origin = f"http://{HOST}:{server.server_port}"
            server.allowed_origins = {server.origin}
            if public_origin:
                server.allowed_origins.add(public_origin)
            print(f"游戏页面 {public_origin or server.origin}", flush=True)
            if not public_origin and not webbrowser.open(server.origin):
                print("请在浏览器地址栏打开上面的地址。", flush=True)
            server.serve_forever()
    finally:
        if screen is not None:
            screen.close()


def main(*, browser_capture=False, benchmark_map=None, live_benchmark=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--browser-capture", action="store_true", default=browser_capture,
                        help="Capture the in-browser game canvas and HUD.")
    parser.add_argument("--benchmark-map", type=int, default=benchmark_map, metavar="N",
                        help="Play distinct benchmark map N, starting at 1.")
    parser.add_argument("--public-url", metavar="HTTPS_URL", help="Public HTTPS origin for browser capture.")
    args = parser.parse_args()
    public_origin = None
    if args.public_url:
        if not args.browser_capture:
            parser.error("--public-url requires browser capture.")
        try:
            url = urlsplit(args.public_url)
            port = url.port
        except ValueError:
            parser.error("--public-url must be a valid HTTPS origin.")
        if (url.scheme != "https" or not url.hostname or url.username is not None
                or url.path not in ("", "/") or url.query or url.fragment):
            parser.error("--public-url must be an HTTPS origin, e.g. https://example.com:8443.")
        host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
        public_origin = f"https://{host}" + (f":{port}" if port not in (None, 443) else "")
    seed = None
    live_plan = None
    if live_benchmark:
        plan = json.loads((ROOT / "benchmark" / "plan.json").read_bytes())
        trials = plan["trials"][:6]
        if len(trials) != 6 or len({trial["seed"] for trial in trials}) != 6:
            raise ValueError("评测清单的前六局必须使用不同的地图")
        live_plan = {"trials": trials, "seconds_per_trial": plan["seconds_per_trial"]}
        print("真机评测：前台连续玩 6 张固定地图，每局最多 "
              f"{plan['seconds_per_trial']} 秒。", flush=True)
    elif args.benchmark_map is not None:
        plan = json.loads((ROOT / "benchmark" / "plan.json").read_bytes())
        seeds = list(dict.fromkeys(trial["seed"] for trial in plan["trials"]))
        if not 1 <= args.benchmark_map <= len(seeds):
            parser.error(f"Choose --benchmark-map between 1 and {len(seeds)}.")
        seed = seeds[args.benchmark_map - 1]
        print(f"实玩 benchmark 地图 {args.benchmark_map}，seed {seed}", flush=True)
    print("正在查找本地模型权重……", flush=True)
    serve(resolve_checkpoint(args.checkpoint), args.device, browser_capture=args.browser_capture,
          map_seed=seed, live_plan=live_plan, public_origin=public_origin)


def report_startup_failure(error):
    print(f"启动失败：{error}", file=sys.stderr, flush=True)
    log = ROOT / "play-model-error.log"
    try:
        log.write_text(traceback.format_exc(), encoding="utf-8")
        print(f"详细报错已保存到 {log}", file=sys.stderr, flush=True)
    except OSError:
        traceback.print_exc()
    if sys.stdin.isatty():
        try:
            input("按 Enter 关闭。")
        except (EOFError, KeyboardInterrupt):
            pass


def launch(**options):
    try:
        main(**options)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        report_startup_failure(error)
        raise SystemExit(1) from None


if __name__ == "__main__":
    launch()
