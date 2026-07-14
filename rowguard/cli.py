"""Shared command-line plumbing for the scripts in scripts/."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .seed import set_seed

_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def build_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(_DEFAULT_CONFIG),
                   help="base config YAML (default: configs/default.yaml)")
    p.add_argument("--override", action="append", default=[],
                   help="additional YAML file(s) merged on top; repeatable")
    p.add_argument("--set", dest="sets", action="append", default=[],
                   help="dotted key=value override, e.g. --set train.epochs=5; repeatable")
    return p


def bootstrap(args):
    """Load the (merged) config and seed all RNGs."""
    cfg = load_config(args.config, overrides=args.override, sets=args.sets)
    set_seed(cfg.seed, deterministic=cfg.get("deterministic", True))
    return cfg
