"""Persistent Windows DXGI desktop capture for model play."""
from concurrent.futures import ThreadPoolExecutor
from _ctypes import COMError
import ctypes
from pathlib import Path
import sys
import time

from PIL import Image

DEPENDENCIES = Path(__file__).resolve().parent.parent.joinpath(".capture_deps")
CAPTURE_ERRORS = (ImportError, OSError, RuntimeError, ValueError, COMError)


class FastScreenCapture:
    def __init__(self, encode, fallback):
        self._encode = encode
        self._fallback = fallback
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mossbound-capture")
        self._camera = None
        self._disabled = False

    def _disable(self, error):
        self._disabled = True
        print(f"快速截屏暂不可用，使用 Windows 普通截屏：{error}", flush=True)

    def _prepare(self):
        if self._disabled or self._camera is not None:
            return
        try:
            if ctypes.windll.user32.GetSystemMetrics(80) != 1:
                raise RuntimeError("DXGI fast capture requires one monitor")
            if DEPENDENCIES.is_dir() and str(DEPENDENCIES) not in sys.path:
                sys.path.insert(0, str(DEPENDENCIES))
            import dxcam
            self._camera = dxcam.create(output_color="RGB", backend="dxgi", processor_backend="numpy")
        except CAPTURE_ERRORS as error:
            self._disable(error)

    def prepare(self):
        self._worker.submit(self._prepare).result()

    def _grab(self):
        self._prepare()
        if self._camera is None:
            return None
        return self._camera.grab(new_frame_only=False)

    def _capture(self):
        if not self._disabled:
            try:
                started = time.time_ns()
                frame = self._grab()
                timestamp = round((started + time.time_ns()) / 2_000_000)
                if frame is not None:
                    return timestamp, self._encode(Image.fromarray(frame))
            except CAPTURE_ERRORS as error:
                self._disable(error)
        return self._fallback()

    def __call__(self):
        return self._worker.submit(self._capture).result()

    def close(self):
        try:
            if self._camera is not None:
                self._worker.submit(self._camera.release).result()
        finally:
            self._worker.shutdown(wait=True)
