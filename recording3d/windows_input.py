"""Read Windows Raw Input while the selected game window has focus."""

import ctypes as ct
from ctypes import wintypes as win
from time import perf_counter_ns

import win32api
import win32gui


KEYS = {code: chr(code) for code in (*range(65, 91), *range(48, 58))}
KEYS.update({code: f"F{code - 111}" for code in range(112, 124)})
KEYS.update({9: "Tab", 13: "Enter", 27: "Esc", 32: "Space",
             160: "LeftShift", 161: "RightShift", 162: "LeftCtrl", 163: "RightCtrl",
             164: "LeftAlt", 165: "RightAlt"})
BUTTONS = {1: ("Left", 1), 4: ("Right", 2), 16: ("Middle", 4)}
WM_INPUT = 0x00FF
WM_HOTKEY = 0x0312
MOD_CONTROL, MOD_WIN, MOD_NOREPEAT = 0x0002, 0x0008, 0x4000
VK_I, VK_F10 = ord("I"), 0x79
INPUTSINK = 0x100
REMOVE = 1


class RawDevice(ct.Structure):
    _fields_ = [("page", win.USHORT), ("usage", win.USHORT), ("flags", win.DWORD),
                ("target", win.HWND)]


class RawHeader(ct.Structure):
    _fields_ = [("kind", win.DWORD), ("size", win.DWORD), ("device", win.HANDLE),
                ("parameter", win.WPARAM)]


class RawKeyboard(ct.Structure):
    _fields_ = [("scan", win.USHORT), ("flags", win.USHORT), ("reserved", win.USHORT),
                ("vk", win.USHORT), ("message", win.UINT), ("extra", win.ULONG)]


class RawMouse(ct.Structure):
    _fields_ = [("flags", win.USHORT), ("buttons", win.ULONG), ("raw_buttons", win.ULONG),
                ("dx", win.LONG), ("dy", win.LONG), ("extra", win.ULONG)]


USER = ct.WinDLL("user32", use_last_error=True)
USER.RegisterRawInputDevices.argtypes = [ct.POINTER(RawDevice), win.UINT, win.UINT]
USER.RegisterRawInputDevices.restype = win.BOOL
USER.GetRawInputData.argtypes = [win.HANDLE, win.UINT, ct.c_void_p, ct.POINTER(win.UINT), win.UINT]
USER.GetRawInputData.restype = win.UINT
USER.RegisterHotKey.argtypes = [win.HWND, ct.c_int, win.UINT, win.UINT]
USER.RegisterHotKey.restype = win.BOOL
USER.UnregisterHotKey.argtypes = [win.HWND, ct.c_int]
USER.UnregisterHotKey.restype = win.BOOL


def now_us():
    return perf_counter_ns() // 1000


def key_code(raw):
    if raw.vk == 16:
        return 161 if raw.scan == 0x36 else 160
    if raw.vk in (17, 18):
        return (162 if raw.vk == 17 else 164) + bool(raw.flags & 2)
    return raw.vk


def initial_buttons():
    down = lambda vk: win32api.GetAsyncKeyState(vk) & 0x8000
    keys = {vk for vk in KEYS if down(vk)}
    if down(17):
        keys.discard(VK_I)
    if down(91) or down(92):
        keys.discard(VK_F10)
    return keys, {name for name, vk in BUTTONS.values() if down(vk)}


class RawInput:
    def __init__(self, callbacks):
        USER.SetProcessDpiAwarenessContext(ct.c_void_p(-4))
        self.callbacks = callbacks
        self.error = None
        window_class = win32gui.WNDCLASS()
        window_class.hInstance = win32api.GetModuleHandle(None)
        window_class.lpszClassName = "InfectGameRecorderRawInput"
        window_class.lpfnWndProc = self.dispatch
        atom = win32gui.RegisterClass(window_class)
        self.hwnd = win32gui.CreateWindowEx(0, atom, "", 0, 0, 0, 0, 0, -3, 0,
                                           window_class.hInstance, None)
        self.buffer = ct.create_string_buffer(1024)
        self.hotkeys = []
        try:
            self.register(INPUTSINK, self.hwnd)
            shortcuts = ((MOD_CONTROL, VK_I, "Ctrl+I"), (MOD_WIN, VK_F10, "Win+F10"))
            for index, (modifier, key, label) in enumerate(shortcuts, 1):
                if not USER.RegisterHotKey(self.hwnd, index, MOD_NOREPEAT | modifier, key):
                    raise OSError(f"Could not register {label}")
                self.hotkeys.append(index)
        except Exception:
            self.close()
            raise

    def register(self, flags, hwnd):
        devices = (RawDevice * 2)(RawDevice(1, 2, flags, hwnd), RawDevice(1, 6, flags, hwnd))
        if not USER.RegisterRawInputDevices(devices, len(devices), ct.sizeof(RawDevice)):
            raise ct.WinError(ct.get_last_error())

    def packet(self, lparam):
        size = win.UINT(len(self.buffer))
        read = USER.GetRawInputData(lparam, 0x10000003, self.buffer, ct.byref(size),
                                    ct.sizeof(RawHeader))
        if read == 0xFFFFFFFF:
            raise ct.WinError(ct.get_last_error())
        kind = RawHeader.from_buffer(self.buffer).kind
        cls = {0: RawMouse, 1: RawKeyboard}.get(kind)
        if cls and read >= ct.sizeof(RawHeader) + ct.sizeof(cls):
            return cls.from_buffer_copy(self.buffer, ct.sizeof(RawHeader))
        return None

    def dispatch(self, hwnd, msg, wparam, lparam):
        try:
            if msg == WM_HOTKEY:
                self.callbacks.hotkey(wparam)
                return 0
            if msg == WM_INPUT and self.callbacks.accept_input():
                at = now_us()
                data = self.packet(lparam)
                if isinstance(data, RawKeyboard):
                    vk = key_code(data)
                    win_pressed = (win32api.GetAsyncKeyState(91) | win32api.GetAsyncKeyState(92)) & 0x8000
                    ctrl_pressed = win32api.GetAsyncKeyState(17) & 0x8000
                    shortcut = (vk == VK_I and ctrl_pressed) or (vk == VK_F10 and win_pressed)
                    if vk in KEYS and not shortcut:
                        self.callbacks.key(at, vk, not data.flags & 1)
                elif isinstance(data, RawMouse):
                    self.callbacks.mouse(at, data, win32gui.GetCursorPos())
        except Exception as exc:
            self.error = exc
        return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)

    def close(self):
        for index in self.hotkeys:
            USER.UnregisterHotKey(self.hwnd, index)
        try:
            self.register(REMOVE, None)
        finally:
            win32gui.DestroyWindow(self.hwnd)
