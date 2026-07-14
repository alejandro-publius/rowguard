"""Precision-spray decision layer.

Each image is divided into a grid of cells. A cell is marked *spray* if its predicted
weed-pixel fraction exceeds a threshold. Two metrics summarise the tradeoff:

    herbicide_saved = fraction of cells NOT sprayed
    weed_recall     = fraction of true (ground-truth) weed area that lies in sprayed cells

An optional uncertainty rule sprays any low-confidence cell regardless of its weed
fraction — the safe default for a real sprayer — which trades some herbicide savings
for higher weed recall.

All functions are pure NumPy so the logic is unit-testable without a GPU or a model.
"""
from __future__ import annotations

import numpy as np

WEED_CLASS = 2


def _grid_dims(H, W, grid):
    # clamp so we never request more cells than pixels (which would create zero-width
    # phantom cells that never spray yet inflate herbicide_saved).
    return min(int(grid[0]), H), min(int(grid[1]), W)


def _cell_bounds(H, W, grid):
    rows, cols = _grid_dims(H, W, grid)
    ys = np.linspace(0, H, rows + 1).round().astype(int)
    xs = np.linspace(0, W, cols + 1).round().astype(int)
    return ys, xs


def cell_weed_fraction(pred: np.ndarray, grid) -> np.ndarray:
    """Per-cell fraction of pixels predicted as weed -> array [rows, cols]."""
    H, W = pred.shape
    rows, cols = _grid_dims(H, W, grid)
    ys, xs = _cell_bounds(H, W, grid)
    frac = np.zeros((rows, cols), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            cell = pred[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            frac[r, c] = float((cell == WEED_CLASS).mean()) if cell.size else 0.0
    return frac


def per_pixel_confidence(prob: np.ndarray, metric="max_prob") -> np.ndarray:
    """Confidence in [0,1] per pixel. prob is [C,H,W] softmax."""
    if metric == "max_prob":
        return prob.max(axis=0)
    if metric == "entropy":
        eps = 1e-8
        C = prob.shape[0]
        ent = -(prob * np.log(prob + eps)).sum(axis=0) / np.log(C)
        return 1.0 - ent
    raise ValueError(f"unknown confidence metric '{metric}'")


def cell_mean(pixel_map: np.ndarray, grid) -> np.ndarray:
    H, W = pixel_map.shape
    rows, cols = _grid_dims(H, W, grid)
    ys, xs = _cell_bounds(H, W, grid)
    out = np.zeros((rows, cols), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            cell = pixel_map[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            out[r, c] = float(cell.mean()) if cell.size else 0.0
    return out


def spray_decision(pred, grid, threshold, prob=None, uncertainty=False,
                   conf_metric="max_prob", conf_threshold=0.5) -> np.ndarray:
    """Boolean [rows, cols] spray map.

    Spray a cell if weed_fraction > threshold, OR (if uncertainty is on) if the cell's
    mean confidence is below conf_threshold.
    """
    spray = cell_weed_fraction(pred, grid) > threshold
    if uncertainty and prob is not None:
        conf = cell_mean(per_pixel_confidence(prob, conf_metric), grid)
        spray = spray | (conf < conf_threshold)
    return spray


def _weed_pixels_in_sprayed(target, spray_map, grid):
    """(GT weed px inside sprayed cells, total GT weed px)."""
    H, W = target.shape
    rows, cols = _grid_dims(H, W, grid)
    ys, xs = _cell_bounds(H, W, grid)
    weed_total = int((target == WEED_CLASS).sum())
    weed_in = 0
    for r in range(rows):
        for c in range(cols):
            if spray_map[r, c]:
                cell = target[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
                weed_in += int((cell == WEED_CLASS).sum())
    return weed_in, weed_total


def evaluate_spray(outputs, grid, threshold, uncertainty=False,
                   conf_metric="max_prob", conf_threshold=0.5) -> dict:
    """Aggregate spray metrics over a list of inference outputs (dataset-level)."""
    total_cells = sprayed_cells = weed_in = weed_total = 0
    for o in outputs:
        sm = spray_decision(
            o["pred"], grid, threshold, o.get("prob"), uncertainty, conf_metric, conf_threshold
        )
        total_cells += sm.size
        sprayed_cells += int(sm.sum())
        wi, wt = _weed_pixels_in_sprayed(o["target"], sm, grid)
        weed_in += wi
        weed_total += wt
    return {
        "threshold": float(threshold),
        "uncertainty": bool(uncertainty),
        "herbicide_saved": 1.0 - sprayed_cells / total_cells if total_cells else float("nan"),
        "weed_recall": weed_in / weed_total if weed_total else float("nan"),
        "sprayed_cells": sprayed_cells,
        "total_cells": total_cells,
    }


def sweep_thresholds(outputs, grid, thresholds, uncertainty=False,
                     conf_metric="max_prob", conf_threshold=0.5):
    return [
        evaluate_spray(outputs, grid, t, uncertainty, conf_metric, conf_threshold)
        for t in thresholds
    ]
