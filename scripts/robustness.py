#!/usr/bin/env python
"""Robustness analysis: ID vs OOD drop, failure modes, worst cases, aug recovery."""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rowguard.cli import bootstrap, build_parser  # noqa: E402
from rowguard.data import build_dataloaders  # noqa: E402
from rowguard.pipelines import run_robustness  # noqa: E402
from rowguard.utils import ensure_dir, get_device  # noqa: E402


def main():
    p = build_parser(__doc__)
    p.add_argument("--baseline", required=True, help="baseline checkpoint")
    p.add_argument("--robust", default=None, help="robust-augmentation checkpoint (optional)")
    args = p.parse_args()
    cfg = bootstrap(args)

    device = get_device(cfg)
    loaders, meta = build_dataloaders(cfg)
    ensure_dir(cfg.paths.outputs)
    results = str(Path(cfg.paths.results) / "metrics.json")
    run_robustness(cfg, args.baseline, args.robust, loaders, device, meta,
                   cfg.paths.outputs, results)


if __name__ == "__main__":
    main()
