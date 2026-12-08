"""Fixed-seed Mossbound gameplay benchmark against the configured inference API."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid

import requests
import websocket

ROOT = Path(__file__).resolve().parents[1]
BENCH = Path(__file__).resolve().parent



class BrowserPage:
    def __init__(self, address):
        self.address = address
        response = requests.put(address + "/json/new?about:blank", timeout=7)
        response.raise_for_status()
        tab = response.json()
        self.tab_id = tab["id"]
        self.sock = websocket.create_connection(tab["webSocketDebuggerUrl"], timeout=12, suppress_origin=True)
        self.number = 0
        self.last_picture = None
        self.call("Page.enable")
        self.call("Emulation.setDeviceMetricsOverride", width=640, height=400, deviceScaleFactor=1, mobile=False)
        self.call("Page.addScriptToEvaluateOnNewDocument", source=(
            "window.requestAnimationFrame = () => 0;"
            "window.addEventListener('blur', event => event.stopImmediatePropagation(), true);"
        ))
        self.call("Page.navigate", url=(ROOT / "dist" / "index.html").as_uri())
        for _ in range(50):
            if self.eval("typeof tick === 'function' && typeof layoutSeed !== 'undefined'"):
                break
            time.sleep(.05)
        else:
            raise RuntimeError("The game did not load")
        self.eval((BENCH / "game_driver.js").read_text(encoding="utf-8"))

    def call(self, method, **params):
        self.number += 1
        self.sock.send(json.dumps({"id": self.number, "method": method, "params": params}))
        while True:
            reply = json.loads(self.sock.recv())
            if reply.get("id") != self.number:
                continue
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply["result"]

    def eval(self, expression):
        answer = self.call("Runtime.evaluate", expression=expression, returnByValue=True)
        if "exceptionDetails" in answer:
            raise RuntimeError(answer["exceptionDetails"])
        return answer["result"].get("value")

    def picture(self):
        same = self.eval("benchmark.unchangedPicture()")
        if self.last_picture is None or not same:
            data = self.call("Page.captureScreenshot", format="jpeg", quality=80, fromSurface=True)["data"]
            self.last_picture = base64.b64decode(data)
        return self.last_picture

    def close(self):
        self.sock.close()
        requests.get(self.address + "/json/close/" + self.tab_id, timeout=5)
