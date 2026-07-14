"""Tiny YAML-backed config with attribute + dict access, deep-merge overrides,
and dotted command-line ``--set`` overrides.

A single canonical file (``configs/default.yaml``) holds every key; override files
and ``--set key=value`` flags patch a subset on top of it.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


class Config:
    """Read-only nested view over a plain dict, supporting ``cfg.a.b`` and ``cfg['a']``."""

    def __init__(self, data: dict):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, key):
        if key == "_data":
            raise AttributeError(key)
        data = object.__getattribute__(self, "_data")
        if key not in data:
            raise AttributeError(
                f"config has no key '{key}' (available: {sorted(data)})"
            )
        val = data[key]
        return Config(val) if isinstance(val, dict) else val

    def __getitem__(self, key):
        val = self._data[key]
        return Config(val) if isinstance(val, dict) else val

    def __contains__(self, key):
        return key in self._data

    def get(self, dotted: str, default=None):
        """Fetch a nested value by dotted path, returning a plain dict/list/scalar."""
        cur = self._data
        for part in dotted.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return default
        return cur

    def to_dict(self) -> dict:
        return copy.deepcopy(self._data)

    def __repr__(self):
        return f"Config({self._data!r})"


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base`` (override wins)."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _parse_value(raw: str):
    """Parse a --set value. Recovers numeric strings that PyYAML (YAML 1.1) leaves as
    str, notably scientific notation like ``1e-3`` — so ``--set train.lr=1e-3`` yields a
    float, not the string "1e-3" that would crash the optimizer."""
    val = yaml.safe_load(raw)
    if isinstance(val, str):
        s = val.strip()
        for cast in (int, float):
            try:
                return cast(s)
            except ValueError:
                continue
    return val


def _set_dotted(data: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    cur = data
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
        if not isinstance(cur, dict):
            raise ValueError(f"cannot set '{dotted}': '{part}' is not a mapping")
    cur[parts[-1]] = value


def load_config(path, overrides=None, sets=None) -> Config:
    """Load the base YAML, deep-merge any override files, then apply ``--set`` pairs.

    Parameters
    ----------
    path : str | Path                base YAML file
    overrides : list[str | Path]     additional YAML files merged on top, in order
    sets : list[str]                 ``"a.b.c=value"`` strings (value parsed as YAML)
    """
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    for over in overrides or []:
        with open(over) as fh:
            data = deep_merge(data, yaml.safe_load(fh) or {})
    for item in sets or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got '{item}'")
        key, raw = item.split("=", 1)
        _set_dotted(data, key.strip(), _parse_value(raw))
    return Config(data)


def save_config(cfg: Config, path) -> None:
    """Dump the resolved config next to the results for reproducibility."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)
