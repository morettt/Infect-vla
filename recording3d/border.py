"""Click-through recording outline, excluded from Windows Graphics Capture."""

import ctypes
from ctypes import wintypes
import sys

import win32api
import win32con as wc
import win32gui as gui


class RecordingBorder:
    def __init__(self):
        self.hwnd = None
        cls = gui.WNDCLASS()
        cls.hInstance = win32api.GetModuleHandle(None)
        cls.lpszClassName = "InfectRecordingBorder"
        cls.lpfnWndProc = gui.DefWindowProc
        self.brush = gui.CreateSolidBrush(win32api.RGB(255, 20, 35))
        cls.hbrBackground = self.brush
        self.atom = gui.RegisterClass(cls)
        self.instance = cls.hInstance

    def show(self, monitor_index):
        # Older Windows versions replace excluded windows with black pixels.
        if sys.getwindowsversion().build < 19041:
            raise OSError("Recording border requires Windows 10 2004 or later")
        left, top, right, bottom = win32api.EnumDisplayMonitors()[monitor_index - 1][2]
        w, h = right - left, bottom - top
        thickness = max(8, round(h / 135))
        flags = (wc.WS_EX_LAYERED | wc.WS_EX_TRANSPARENT | wc.WS_EX_TOOLWINDOW
                 | wc.WS_EX_NOACTIVATE | wc.WS_EX_TOPMOST)
        self.hwnd = gui.CreateWindowEx(flags, self.atom, "", wc.WS_POPUP,
                                       left, top, w, h, 0, 0, self.instance, None)
        try:
            gui.SetLayeredWindowAttributes(self.hwnd, 0, 255, wc.LWA_ALPHA)
            outer = gui.CreateRectRgnIndirect((0, 0, w, h))
            inner = gui.CreateRectRgnIndirect((thickness, thickness, w-thickness, h-thickness))
            try:
                gui.CombineRgn(outer, outer, inner, wc.RGN_DIFF)
                gui.SetWindowRgn(self.hwnd, outer, True)
            except Exception:
                gui.DeleteObject(outer)
                raise
            finally:
                gui.DeleteObject(inner)
            affinity = ctypes.windll.user32.SetWindowDisplayAffinity
            affinity.argtypes = (wintypes.HWND, wintypes.DWORD)
            if not affinity(self.hwnd, 0x11):  # WDA_EXCLUDEFROMCAPTURE
                raise ctypes.WinError()
            gui.ShowWindow(self.hwnd, wc.SW_SHOWNOACTIVATE)
            gui.UpdateWindow(self.hwnd)
            dc = gui.GetDC(self.hwnd)
            try:
                gui.FillRect(dc, (0, 0, w, h), self.brush)
            finally:
                gui.ReleaseDC(self.hwnd, dc)
        except Exception:
            self.hide()
            raise

    def hide(self):
        if self.hwnd is not None:
            gui.DestroyWindow(self.hwnd)
            self.hwnd = None
