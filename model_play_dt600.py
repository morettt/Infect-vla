"""Play Mossbound with a local 600 ms checkpoint, using desktop screenshots."""
import argparse
import base64
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from threading import Lock
from time import time_ns
from uuid import UUID
import webbrowser

from mss import MSS
from PIL import Image
import torch

from fast_capture import FastScreenCapture
from model_files import resolve_checkpoint
from predictor import Predictor, validate_history


ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
HOST, PORT = "127.0.0.1", 37634
ORIGIN = f"http://{HOST}:{PORT}"
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/game.js": ("game.js", "text/javascript"), "/recording.js": ("recording.js", "text/javascript"),
          "/model-play-dt600.js": ("model-play-dt600.js", "text/javascript")}


def encode_screen(image):
    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
    with BytesIO() as buf:
        image.convert("RGB").save(buf, format="JPEG", quality=80, optimize=True)
        return buf.getvalue()


def fallback_capture():
    with MSS() as screen:
        before = time_ns()
        shot = screen.grab(screen.monitors[1])
        stamp = round((before + time_ns()) / 2_000_000)
    image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    return stamp, encode_screen(image)


def serve(checkpoint, device):
    torch.set_num_threads(4)
    predictor = Predictor(checkpoint, device=device)
    print(f"Loaded epoch {predictor.epoch} on {predictor.device}. F8 toggles the model.", flush=True)
    screen = FastScreenCapture(encode_screen, fallback_capture)
    sessions, lock = OrderedDict(), Lock()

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
                body = body.replace(b"</head>", b'<script defer src="model-play-dt600.js"></script>\n</head>', 1)
            self.reply(200, body, content_type)

        def do_POST(self):
            if self.headers.get("Origin") != ORIGIN or self.path not in ("/capture", "/infer"):
                self.respond(403, {"error": "Request must come from the local game"})
                return
            try:
                with lock:
                    if self.path == "/capture":
                        stamp, jpeg = screen()
                        result = {"at": stamp, "jpeg": base64.b64encode(jpeg).decode("ascii")}
                    else:
                        size = int(self.headers.get("Content-Length", "0"))
                        if not 0 < size <= 3_000_000:
                            raise ValueError("Invalid inference payload")
                        payload = json.loads(self.rfile.read(size))
                        session = UUID(payload["session"])
                        sequence = int(payload["sequence"])
                        times, history = payload["times"], payload["history"]
                        validate_history(times, history)
                        state = sessions.get(session, {}) if sequence else {}
                        frames = {stamp: state[stamp] for stamp in times[:-1]}
                        jpeg = base64.b64decode(payload["jpeg"], validate=True)
                        frames[times[-1]] = predictor.encode(jpeg).cpu()
                        masks = predictor.predict(list(frames.values()), times, history, session.int, sequence)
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

        def log_message(self, *_):
            pass

    try:
        screen.prepare()
        with ThreadingHTTPServer((HOST, PORT), GameHandler) as server:
            webbrowser.open(ORIGIN)
            server.serve_forever()
    finally:
        screen.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    try:
        checkpoint = resolve_checkpoint(args.checkpoint)
    except ValueError as error:
        parser.error(str(error))
    try:
        serve(checkpoint, args.device)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
