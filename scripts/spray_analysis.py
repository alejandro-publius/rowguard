#!/usr/bin/env python
"""Spray-decision analysis: threshold sweep, herbicide-saved vs weed-recall curve,
uncertainty variant, and spray-decision overlays."""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rowguard.cli import bootstrap, build_parser  # noqa: E402
from rowguard.data import build_dataloaders  # noqa: E402
from rowguard.pipelines import run_spray  # noqa: E402
from rowguard.utils import ensure_dir, get_device  # noqa: E402


def main():
    p = build_parser(__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="ood", choices=["train", "val", "id_ref", "ood"])
    args = p.parse_args()
    cfg = bootstrap(args)

    device = get_device(cfg)
    loaders, _ = build_dataloaders(cfg)
    ensure_dir(cfg.paths.outputs)
    results = str(Path(cfg.paths.results) / "metrics.json")
    run_spray(cfg, args.checkpoint, loaders, device, args.split, cfg.paths.outputs, results)


if __name__ == "__main__":
    main()
