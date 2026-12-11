"""Manifest I/O for the DT600 reproduction."""
import json


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)
