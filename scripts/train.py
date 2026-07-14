#!/usr/bin/env python
"""Train one segmentation model; save the best checkpoint and training curves."""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rowguard.cli import bootstrap, build_parser  # noqa: E402
from rowguard.data import build_dataloaders  # noqa: E402
from rowguard.pipelines import run_train  # noqa: E402
from rowguard.utils import ensure_dir, get_device  # noqa: E402


def main():
    p = build_parser(__doc__)
    p.add_argument("--tag", default=None, help="name for the checkpoint/curves (default: arch_augment)")
    p.add_argument("--out", default=None, help="checkpoint path (default: <checkpoints>/<tag>.pt)")
    args = p.parse_args()
    cfg = bootstrap(args)

    device = get_device(cfg)
    loaders, meta = build_dataloaders(cfg)
    print(f"device={device}  splits={meta}")

    tag = args.tag or f"{cfg.model.arch}_{cfg.train.augment}"
    out = args.out or str(Path(cfg.paths.checkpoints) / f"{tag}.pt")
    ensure_dir(cfg.paths.outputs)
    results = str(Path(cfg.paths.results) / "metrics.json")
    run_train(cfg, loaders, device, out, tag, cfg.paths.outputs, results)


if __name__ == "__main__":
    main()
