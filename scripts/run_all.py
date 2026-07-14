#!/usr/bin/env python
"""Run the full RowGuard pipeline end-to-end:

    make data (if needed) -> train baseline -> train robust -> evaluate (ID)
    -> robustness (ID vs OOD, failure modes, worst cases, aug recovery)
    -> spray-decision analysis (tradeoff + uncertainty)

Laptop CPU smoke test:
    python scripts/run_all.py --override configs/smoke.yaml
Full CWFID GPU run:
    python scripts/download_cwfid.py
    python scripts/run_all.py --override configs/cwfid.yaml
"""
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rowguard.cli import bootstrap, build_parser  # noqa: E402
from rowguard.config import Config, deep_merge, save_config  # noqa: E402
from rowguard.data import build_dataloaders  # noqa: E402
from rowguard.pipelines import run_evaluate, run_robustness, run_spray, run_train  # noqa: E402
from rowguard.utils import ensure_dir, get_device, save_json, update_results  # noqa: E402


def _env_meta(cfg, device, meta):
    import torch

    return {
        "seed": cfg.seed,
        "device": str(device),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "model": {"arch": cfg.model.arch, "encoder": cfg.model.encoder,
                  "pretrained": cfg.model.pretrained},
        "dataset": cfg.data.dataset,
        "image_size": list(cfg.data.image_size),
        "splits": meta,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def main():
    p = build_parser(__doc__)
    p.add_argument("--skip-robust", action="store_true",
                   help="skip training the targeted-augmentation model")
    args = p.parse_args()
    cfg = bootstrap(args)

    device = get_device(cfg)
    outputs = str(ensure_dir(cfg.paths.outputs))
    ensure_dir(cfg.paths.results)
    ckpt_dir = ensure_dir(cfg.paths.checkpoints)
    results = str(Path(cfg.paths.results) / "metrics.json")
    save_json(results, {})  # start clean so no stale sections survive from a prior run

    # --- baseline model (light augmentation) ---
    cfg_base = Config(deep_merge(cfg.to_dict(), {"train": {"augment": "baseline"}}))
    loaders, meta = build_dataloaders(cfg_base)
    save_config(cfg_base, Path(cfg.paths.results) / "resolved_config.yaml")
    update_results(results, "run_meta", _env_meta(cfg_base, device, meta))
    print(f"device={device}\nsplits={meta}\nOOD = {meta['ood_description']}\n")

    base_ckpt = str(ckpt_dir / "baseline.pt")
    run_train(cfg_base, loaders, device, base_ckpt, "baseline", outputs, results)
    run_evaluate(cfg_base, base_ckpt, loaders, device, "val", results)

    # --- targeted-robustness model (same data, aggressive augmentation) ---
    robust_ckpt = None
    if not args.skip_robust:
        cfg_rob = Config(deep_merge(cfg.to_dict(), {"train": {"augment": "robust"}}))
        loaders_rob, _ = build_dataloaders(cfg_rob)
        robust_ckpt = str(ckpt_dir / "robust.pt")
        run_train(cfg_rob, loaders_rob, device, robust_ckpt, "robust", outputs, results)

    # --- robustness analysis (uses the shared eval loaders) ---
    run_robustness(cfg_base, base_ckpt, robust_ckpt, loaders, device, meta, outputs, results)

    # --- spray decision on the OOD set with the deployment model ---
    deploy_ckpt = robust_ckpt or base_ckpt
    run_spray(cfg_base, deploy_ckpt, loaders, device, "ood", outputs, results)

    print(f"\nDONE. Metrics -> {results}   Plots/images -> {outputs}/")


if __name__ == "__main__":
    main()
