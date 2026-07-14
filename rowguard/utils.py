"""Small IO / device / results helpers shared across scripts."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def ensure_dir(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_device(cfg):
    """Resolve cfg.device ('auto'|'cpu'|'cuda') to a torch.device that actually exists."""
    import torch

    want = getattr(cfg, "device", "auto")
    if want == "auto":
        want = "cuda" if torch.cuda.is_available() else "cpu"
    if want == "cuda" and not torch.cuda.is_available():
        print("[rowguard] cuda requested but unavailable; falling back to cpu")
        want = "cpu"
    return torch.device(want)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


class Timer:
    """Context manager that records wall-clock seconds."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._t0
        return False


def _to_jsonable(obj):
    """Recursively convert numpy scalars/arrays so json.dump succeeds."""
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def save_json(path, data) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as fh:
        json.dump(_to_jsonable(data), fh, indent=2)


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def update_results(results_path, section: str, payload: dict) -> dict:
    """Merge ``payload`` into ``results_path`` under ``section`` (single results file)."""
    results_path = Path(results_path)
    if results_path.exists():
        data = load_json(results_path)
    else:
        data = {}
    data[section] = _to_jsonable(payload)
    save_json(results_path, data)
    return data
