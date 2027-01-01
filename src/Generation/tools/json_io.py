"""Atomic JSON I/O for experiment records and final exports."""
import json
import math
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, value, *, report=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    options = {"ensure_ascii": False, "indent": 2, "allow_nan": False}
    if report:
        text = json.dumps(_report_value(value), default=str, **options)
    else:
        text = json.dumps(value, **options) + "\n"
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _report_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _report_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_report_value(item) for item in value]
    return value
