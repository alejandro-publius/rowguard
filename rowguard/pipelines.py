"""Reusable orchestration: train / evaluate / robustness / spray.

Both the standalone scripts and scripts/run_all.py call these functions, so the
end-to-end behaviour is defined once. Each writes a section into a single results
JSON and its plots/images into the outputs folder.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .engine import evaluate, run_inference, train_one_epoch
from .losses import build_loss
from .metrics import SegMetrics
from .model import build_model, load_checkpoint, save_checkpoint
from .robustness import failure_modes, per_image_metrics, worst_cases
from .spray import evaluate_spray, sweep_thresholds
from .utils import count_params, ensure_dir, update_results
from .viz import save_curves, save_spray_overlay, save_tradeoff, save_triptych


def _num(x):
    return None if (x is None or (isinstance(x, float) and math.isnan(x))) else float(x)


def aggregate_metrics(outputs, num_classes, class_names) -> dict:
    m = SegMetrics(num_classes, class_names)
    for o in outputs:
        m.update(o["pred"], o["target"])
    return m.summary()


# --------------------------------------------------------------------------- #
#  Training
# --------------------------------------------------------------------------- #
def fit(cfg, loaders, device, out_path, tag="") -> dict:
    """Train a model, keeping the best checkpoint by validation mIoU."""
    class_names = list(cfg.data.class_names)
    model = build_model(cfg).to(device)
    loss_fn = build_loss(cfg, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )

    history = {"epoch": [], "train_loss": [], "val_miou": []}
    best_score, best_summary, saved = -1.0, None, False
    patience, since_improve = cfg.train.early_stop_patience, 0
    scaler = (
        torch.amp.GradScaler("cuda")
        if (cfg.train.amp and device.type == "cuda")
        else None
    )

    for epoch in range(1, cfg.train.epochs + 1):
        loss = train_one_epoch(
            model, loaders["train"], optimizer, loss_fn, device, amp=cfg.train.amp, scaler=scaler
        )
        val = evaluate(model, loaders["val"], device, cfg.data.num_classes, class_names)
        score = -1.0 if (val["miou"] is None or math.isnan(val["miou"])) else val["miou"]
        history["epoch"].append(epoch)
        history["train_loss"].append(loss)
        history["val_miou"].append(_num(val["miou"]))
        print(f"[{tag}] epoch {epoch:>3}/{cfg.train.epochs}  loss {loss:.4f}  val_mIoU {score:.4f}")

        if score > best_score:
            best_score, best_summary, saved = score, val, True
            save_checkpoint(
                model, out_path,
                meta={"tag": tag, "epoch": epoch, "val": val, "config": cfg.to_dict()},
            )
            since_improve = 0
        else:
            since_improve += 1
            if patience and since_improve >= patience:
                print(f"[{tag}] early stopping at epoch {epoch}")
                break

    if not saved:  # degenerate case: always keep a usable checkpoint
        save_checkpoint(model, out_path, meta={"tag": tag, "val": best_summary, "config": cfg.to_dict()})

    return {
        "tag": tag,
        "checkpoint": str(out_path),
        "history": history,
        # report None (not the -1.0 sentinel) if no epoch ever produced a valid mIoU
        "best_val_miou": _num(best_score) if best_summary is not None else None,
        "best_val": best_summary,
        "params": count_params(model),
    }


def run_train(cfg, loaders, device, out_path, tag, outputs_dir, results_path) -> dict:
    res = fit(cfg, loaders, device, out_path, tag=tag)
    curve_path = Path(outputs_dir) / f"training_curves_{tag}.png"
    save_curves(res["history"], curve_path)
    update_results(
        results_path,
        f"train_{tag}",
        {
            "checkpoint": res["checkpoint"],
            "params": res["params"],
            "best_val_miou": res["best_val_miou"],
            "best_val": res["best_val"],
            "epochs_run": len(res["history"]["epoch"]),
            "curve_plot": str(curve_path),
        },
    )
    return res


# --------------------------------------------------------------------------- #
#  Evaluation (in-distribution report)
# --------------------------------------------------------------------------- #
def run_evaluate(cfg, checkpoint, loaders, device, split="val", results_path=None) -> dict:
    model = build_model(cfg).to(device)
    load_checkpoint(model, checkpoint, map_location=device)
    summary = evaluate(model, loaders[split], device, cfg.data.num_classes, list(cfg.data.class_names))
    print(f"[evaluate:{split}] mIoU {summary['miou']:.4f}  Dice {summary['mdice']:.4f}  "
          f"pixel_acc {summary['pixel_acc']:.4f}")
    for cls, v in summary["iou"].items():
        print(f"    IoU {cls:<5} {('  n/a' if v is None else f'{v:.4f}')}")
    if results_path:
        update_results(results_path, f"evaluate_{split}", summary)
    return summary


# --------------------------------------------------------------------------- #
#  Robustness / failure-mode analysis
# --------------------------------------------------------------------------- #
def _class_drop(id_summary, ood_summary):
    out = {}
    for cls in id_summary["iou"]:
        a, b = id_summary["iou"][cls], ood_summary["iou"][cls]
        out[cls] = None if (a is None or b is None) else float(a - b)
    return out


def run_robustness(cfg, baseline_ckpt, robust_ckpt, loaders, device, meta,
                   outputs_dir, results_path) -> dict:
    nc, names = cfg.data.num_classes, list(cfg.data.class_names)
    qual_dir = ensure_dir(Path(outputs_dir) / "failure_cases")

    model = build_model(cfg).to(device)
    load_checkpoint(model, baseline_ckpt, map_location=device)

    id_summary = evaluate(model, loaders["id_ref"], device, nc, names)
    ood_out = run_inference(model, loaders["ood"], device)
    ood_summary = aggregate_metrics(ood_out, nc, names)

    id_miou, ood_miou = _num(id_summary["miou"]), _num(ood_summary["miou"])
    drop = (id_miou - ood_miou) if (id_miou is not None and ood_miou is not None) else None
    drop_txt = "n/a" if drop is None else f"{drop:+.4f}"
    print(f"[robustness] ID mIoU {id_miou} -> OOD mIoU {ood_miou}  (drop {drop_txt})")

    records = per_image_metrics(ood_out, nc, names)
    fm = failure_modes(records, target_metric="iou_weed")
    for note in fm["interpretation"]:
        print(f"    failure mode: {note}")

    # qualitative worst cases (input | GT | prediction)
    worst = worst_cases(ood_out, records, k=min(6, len(ood_out)), metric="miou")
    worst_paths = []
    for o, rec in worst:
        p = qual_dir / f"worst_{o['id']}.png"
        miou_txt = "n/a" if rec["miou"] is None else f"{rec['miou']:.3f}"
        save_triptych(o["image"], o["target"], o["pred"], p,
                      title=f"OOD id={o['id']}  mIoU={miou_txt}")
        worst_paths.append(str(p))

    # per-image CSV
    csv_path = Path(outputs_dir) / "ood_per_image_metrics.csv"
    pd.DataFrame(records).to_csv(csv_path, index=False)

    result = {
        "ood_description": meta["ood_description"],
        "ood_mode": meta["ood_mode"],
        "in_distribution": {"split": "id_ref", "miou": _num(id_summary["miou"]),
                            "iou": id_summary["iou"], "dice": id_summary["dice"]},
        "out_of_distribution": {"split": "ood", "miou": _num(ood_summary["miou"]),
                                "iou": ood_summary["iou"], "dice": ood_summary["dice"]},
        "miou_drop": drop,
        "per_class_iou_drop": _class_drop(id_summary, ood_summary),
        "failure_modes": fm,
        "worst_case_images": worst_paths,
        "per_image_csv": str(csv_path),
    }

    # augmentation recovery
    if robust_ckpt and Path(robust_ckpt).exists():
        rmodel = build_model(cfg).to(device)
        load_checkpoint(rmodel, robust_ckpt, map_location=device)
        r_ood = evaluate(rmodel, loaders["ood"], device, nc, names)
        r_id = evaluate(rmodel, loaders["id_ref"], device, nc, names)
        r_ood_miou = _num(r_ood["miou"])
        recovered = (r_ood_miou - ood_miou) if (r_ood_miou is not None and ood_miou is not None) else None
        gap = drop
        result["augmentation_recovery"] = {
            "baseline_ood_miou": ood_miou,
            "robust_ood_miou": r_ood_miou,
            "robust_id_miou": _num(r_id["miou"]),
            "ood_miou_gain": recovered,
            "fraction_of_gap_recovered": (
                recovered / gap if (recovered is not None and gap and gap > 0) else None
            ),
        }
        gain_txt = "n/a" if recovered is None else f"{recovered:+.4f}"
        print(f"[robustness] targeted augmentation OOD mIoU "
              f"{ood_miou} -> {r_ood_miou} (gain {gain_txt})")

    if results_path:
        update_results(results_path, "robustness", result)
    return result


# --------------------------------------------------------------------------- #
#  Spray-decision analysis
# --------------------------------------------------------------------------- #
def run_spray(cfg, checkpoint, loaders, device, split, outputs_dir, results_path) -> dict:
    model = build_model(cfg).to(device)
    load_checkpoint(model, checkpoint, map_location=device)
    outputs = run_inference(model, loaders[split], device)

    grid = tuple(cfg.spray.grid)
    thresholds = list(cfg.spray.thresholds)
    unc = cfg.spray.uncertainty
    op_thr = cfg.spray.weed_fraction_threshold

    curve_plain = sweep_thresholds(outputs, grid, thresholds, uncertainty=False)
    curves = {"weed-fraction only": curve_plain}
    result = {"split": split, "grid": list(grid), "operating_threshold": op_thr,
              "sweep_no_uncertainty": curve_plain}

    op_plain = evaluate_spray(outputs, grid, op_thr, uncertainty=False)
    result["operating_point_no_uncertainty"] = op_plain
    print(f"[spray:{split}] @thr={op_thr}: herbicide_saved {op_plain['herbicide_saved']:.3f}  "
          f"weed_recall {op_plain['weed_recall']:.3f}")

    if bool(unc.enabled):
        curve_unc = sweep_thresholds(
            outputs, grid, thresholds, uncertainty=True,
            conf_metric=unc.metric, conf_threshold=unc.confidence_threshold,
        )
        curves["+ uncertainty (low-conf → spray)"] = curve_unc
        result["sweep_with_uncertainty"] = curve_unc
        op_unc = evaluate_spray(
            outputs, grid, op_thr, uncertainty=True,
            conf_metric=unc.metric, conf_threshold=unc.confidence_threshold,
        )
        result["operating_point_with_uncertainty"] = op_unc
        print(f"[spray:{split}] @thr={op_thr} +unc: herbicide_saved {op_unc['herbicide_saved']:.3f}  "
              f"weed_recall {op_unc['weed_recall']:.3f}")

    tradeoff_path = Path(outputs_dir) / f"spray_tradeoff_{split}.png"
    save_tradeoff(curves, tradeoff_path, title=f"Spray tradeoff ({split})")
    result["tradeoff_plot"] = str(tradeoff_path)

    # a few spray-decision overlays at the operating threshold
    from .spray import spray_decision

    overlay_dir = ensure_dir(Path(outputs_dir) / "spray_overlays")
    overlays = []
    for o in outputs[: min(4, len(outputs))]:
        sm = spray_decision(o["pred"], grid, op_thr)
        p = overlay_dir / f"spray_{split}_{o['id']}.png"
        save_spray_overlay(o["image"], o["pred"], sm, grid, p, title=f"{split} id={o['id']}")
        overlays.append(str(p))
    result["overlay_images"] = overlays

    if results_path:
        update_results(results_path, f"spray_{split}", result)
    return result
