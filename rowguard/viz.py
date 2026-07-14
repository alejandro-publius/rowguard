"""Plotting helpers: mask colourisation, qualitative triptychs, training curves,
spray tradeoff curves and spray-decision overlays. Uses the Agg backend (no display)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .utils import ensure_dir  # noqa: E402

# soil (brown), crop (green), weed (red) — matches the CWFID colour convention
PALETTE = np.array([[120, 90, 60], [60, 180, 75], [220, 50, 50]], dtype=np.uint8)
CLASS_LABELS = ["soil", "crop", "weed"]


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    return PALETTE[np.clip(mask, 0, len(PALETTE) - 1)]


def _legend_handles():
    return [mpatches.Patch(color=PALETTE[i] / 255.0, label=CLASS_LABELS[i]) for i in range(3)]


def save_triptych(image, gt, pred, path, title=""):
    """input | ground truth | prediction."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    axes[0].imshow(image)
    axes[0].set_title("input")
    axes[1].imshow(colorize_mask(gt))
    axes[1].set_title("ground truth")
    axes[2].imshow(colorize_mask(pred))
    axes[2].set_title("prediction")
    for ax in axes:
        ax.axis("off")
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=3, frameon=False)
    if title:
        fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    ensure_dir(Path(path).parent)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_curves(history: dict, path):
    """history: {'epoch':[...], 'train_loss':[...], 'val_miou':[...]}."""
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(history["epoch"], history["train_loss"], "o-", color="tab:red", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(history["epoch"], history["val_miou"], "s-", color="tab:blue", label="val mIoU")
    ax2.set_ylabel("val mIoU", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.set_ylim(0, 1)
    fig.suptitle("Training curves")
    fig.tight_layout()
    ensure_dir(Path(path).parent)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_tradeoff(curves: dict, path, title="Spray tradeoff"):
    """curves: {label: [ {herbicide_saved, weed_recall}, ... ]}. x=weed recall, y=herbicide saved."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label, points in curves.items():
        pts = sorted(points, key=lambda p: p["weed_recall"])
        xs = [p["weed_recall"] for p in pts]
        ys = [p["herbicide_saved"] for p in pts]
        ax.plot(xs, ys, "o-", label=label)
    ax.set_xlabel("weed recall  (true weed area sprayed)")
    ax.set_ylabel("herbicide saved  (cells not sprayed)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")
    ax.set_title(title)
    fig.tight_layout()
    ensure_dir(Path(path).parent)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_spray_overlay(image, pred, spray_map, grid, path, title=""):
    """Show the input with the cell grid; sprayed cells shaded, and the predicted mask."""
    rows, cols = grid
    H, W = pred.shape
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(image)
    axes[0].set_title("input + spray decision")
    axes[1].imshow(colorize_mask(pred))
    axes[1].set_title("prediction")
    ys = np.linspace(0, H, rows + 1)
    xs = np.linspace(0, W, cols + 1)
    for ax in axes:
        for y in ys:
            ax.axhline(y, color="white", lw=0.5, alpha=0.5)
        for x in xs:
            ax.axvline(x, color="white", lw=0.5, alpha=0.5)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
    for r in range(rows):
        for c in range(cols):
            if spray_map[r, c]:
                axes[0].add_patch(
                    mpatches.Rectangle(
                        (xs[c], ys[r]), xs[c + 1] - xs[c], ys[r + 1] - ys[r],
                        facecolor="red", alpha=0.28, edgecolor="none",
                    )
                )
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    ensure_dir(Path(path).parent)
    fig.savefig(path, dpi=110)
    plt.close(fig)
