"""Robustness & failure-mode analysis.

Computes per-image metrics on the OOD set, correlates accuracy with interpretable
image factors (brightness, blur, weed area, weed-instance size), buckets the results
to expose *where* the model breaks, and selects the worst cases for qualitative export.
"""
from __future__ import annotations

import numpy as np
from skimage.color import rgb2gray
from skimage.filters import laplace
from skimage.measure import label as cc_label

from .metrics import SegMetrics

WEED_CLASS = 2
CROP_CLASS = 1


def image_factors(output) -> dict:
    """Interpretable per-image factors that plausibly drive failures."""
    img = output["image"]
    gt = output["target"]
    gray = rgb2gray(img)
    weed_mask = gt == WEED_CLASS
    # weed instances via connected components on the GT weed mask
    lab = cc_label(weed_mask)
    sizes = np.bincount(lab.ravel())[1:] if lab.max() > 0 else np.array([])
    return {
        "brightness": float(gray.mean()),
        "blur_var_laplacian": float(laplace(gray).var()),  # lower = blurrier
        "weed_area_frac": float(weed_mask.mean()),
        "crop_area_frac": float((gt == CROP_CLASS).mean()),
        "n_weed_instances": int(len(sizes)),
        "mean_weed_instance_px": float(sizes.mean()) if len(sizes) else 0.0,
    }


def per_image_metrics(outputs, num_classes, class_names) -> list:
    """One record per image: mIoU, per-class IoU, and interpretable factors."""
    records = []
    for o in outputs:
        m = SegMetrics(num_classes, class_names)
        m.update(o["pred"], o["target"])
        summ = m.summary()
        rec = {
            "id": o["id"],
            "domain": o["domain"],
            "miou": summ["miou"],
            "iou_soil": summ["iou"].get("soil"),
            "iou_crop": summ["iou"].get("crop"),
            "iou_weed": summ["iou"].get("weed"),
        }
        rec.update(image_factors(o))
        records.append(rec)
    return records


def _safe_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return None
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def failure_modes(records, target_metric="iou_weed") -> dict:
    """Correlate the target metric with each factor and bucket high/low by median.

    Returns correlations and, per factor, the mean target metric in the low vs high
    half — a compact, readable summary of which conditions hurt the model most.
    """
    factors = [
        "brightness",
        "blur_var_laplacian",
        "weed_area_frac",
        "mean_weed_instance_px",
        "n_weed_instances",
    ]
    y = [r[target_metric] for r in records]
    corr = {f: _safe_corr([r[f] for r in records], y) for f in factors}

    buckets = {}
    for f in factors:
        vals = np.array([r[f] for r in records], dtype=np.float64)
        met = np.array(
            [np.nan if r[target_metric] is None else r[target_metric] for r in records],
            dtype=np.float64,
        )
        med = np.nanmedian(vals)
        low = met[vals <= med]
        high = met[vals > med]
        buckets[f] = {
            "median": float(med),
            "mean_metric_low_half": float(np.nanmean(low)) if low.size else None,
            "mean_metric_high_half": float(np.nanmean(high)) if high.size else None,
        }
    return {
        "target_metric": target_metric,
        "correlations": corr,
        "buckets": buckets,
        "interpretation": _interpret(corr, target_metric),
    }


def _interpret(corr, metric_name="iou_weed") -> list:
    """Turn correlations into short plain-language notes (sign-aware)."""
    label = metric_name.replace("iou_", "").replace("_", " ") + " IoU" if metric_name.startswith("iou_") else metric_name
    notes = []
    msg = {
        "brightness": ("darker images", "brighter images"),
        "blur_var_laplacian": ("blurrier images", "sharper images"),
        "weed_area_frac": ("images with less weed area", "images with more weed area"),
        "mean_weed_instance_px": ("smaller weed instances", "larger weed instances"),
        "n_weed_instances": ("fewer weed instances", "more weed instances"),
    }
    for f, r in corr.items():
        if r is None or abs(r) < 0.2:
            continue
        worse, better = msg[f]
        # positive corr: metric rises with factor -> low factor is worse
        hurts = worse if r > 0 else better
        notes.append(f"{label} is lower on {hurts} (r={r:+.2f})")
    return notes


def worst_cases(outputs, records, k=6, metric="miou"):
    """Return the k outputs with the lowest ``metric`` (ties broken by weed IoU)."""
    def key(rec):
        v = rec[metric]
        w = rec.get("iou_weed")
        return (float("inf") if v is None else v, float("inf") if w is None else w)

    order = sorted(range(len(records)), key=lambda i: key(records[i]))[:k]
    return [(outputs[i], records[i]) for i in order]
