#!/usr/bin/env python
"""Generate the synthetic two-domain crop/weed dataset described in the config."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rowguard.cli import bootstrap, build_parser  # noqa: E402
from rowguard.synthetic import generate_dataset  # noqa: E402


def main():
    args = build_parser(__doc__).parse_args()
    cfg = bootstrap(args)
    s = cfg.get("data.synthetic", {})
    split = generate_dataset(
        cfg.data.synthetic_dir,
        n_train=s.get("n_train", 64),
        n_val=s.get("n_val", 16),
        n_ood=s.get("n_ood", 24),
        size=tuple(cfg.data.image_size),
        seed=cfg.seed,
    )
    print(f"Synthetic dataset written to {cfg.data.synthetic_dir}")
    print(f"  train={len(split['train'])} (domain A)  "
          f"val={len(split['val'])} (domain A)  ood={len(split['ood'])} (domain B)")


if __name__ == "__main__":
    main()
