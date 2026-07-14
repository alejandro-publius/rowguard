"""Confusion-matrix based segmentation metrics: per-class IoU, mean IoU, per-class
Dice and pixel accuracy. Works with NumPy arrays or torch tensors."""
from __future__ import annotations

import numpy as np


def _to_numpy(x):
    if hasattr(x, "detach"):  # torch tensor
        return x.detach().cpu().numpy()
    return np.asarray(x)


class SegMetrics:
    """Accumulate an N-class confusion matrix and derive metrics.

    A class absent from *both* prediction and target (zero union) yields IoU = NaN
    and is excluded from the mean — the standard convention that avoids rewarding a
    model for a class that never appears.
    """

    def __init__(self, num_classes: int, class_names=None):
        self.num_classes = num_classes
        self.class_names = list(class_names) if class_names else [str(i) for i in range(num_classes)]
        self.reset()

    def reset(self):
        self.cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, pred, target):
        pred = _to_numpy(pred).reshape(-1)
        target = _to_numpy(target).reshape(-1)
        valid = (target >= 0) & (target < self.num_classes)
        idx = self.num_classes * target[valid].astype(np.int64) + pred[valid].astype(np.int64)
        self.cm += np.bincount(idx, minlength=self.num_classes**2).reshape(
            self.num_classes, self.num_classes
        )

    # --- derived quantities --------------------------------------------------
    def per_class_iou(self):
        diag = np.diag(self.cm).astype(np.float64)
        union = self.cm.sum(1) + self.cm.sum(0) - diag
        iou = np.full(self.num_classes, np.nan)
        nz = union > 0
        iou[nz] = diag[nz] / union[nz]
        return iou

    def per_class_dice(self):
        diag = np.diag(self.cm).astype(np.float64)
        denom = self.cm.sum(1) + self.cm.sum(0)
        dice = np.full(self.num_classes, np.nan)
        nz = denom > 0
        dice[nz] = 2 * diag[nz] / denom[nz]
        return dice

    def mean_iou(self):
        iou = self.per_class_iou()
        return float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else float("nan")

    def mean_dice(self):
        dice = self.per_class_dice()
        return float(np.nanmean(dice)) if np.any(~np.isnan(dice)) else float("nan")

    def pixel_accuracy(self):
        total = self.cm.sum()
        return float(np.diag(self.cm).sum() / total) if total > 0 else float("nan")

    def summary(self) -> dict:
        iou = self.per_class_iou()
        dice = self.per_class_dice()
        return {
            "miou": self.mean_iou(),
            "mdice": self.mean_dice(),
            "pixel_acc": self.pixel_accuracy(),
            "iou": {n: (None if np.isnan(v) else float(v)) for n, v in zip(self.class_names, iou)},
            "dice": {n: (None if np.isnan(v) else float(v)) for n, v in zip(self.class_names, dice)},
        }
