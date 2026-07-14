"""Segmentation losses: cross-entropy, multiclass soft Dice, and their sum."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Multiclass soft Dice loss computed from logits (Laplace-smoothed)."""

    def __init__(self, num_classes: int, eps: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.eps = eps

    def forward(self, logits, target):
        probs = F.softmax(logits, dim=1)
        onehot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        card = probs.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.eps) / (card + self.eps)
        return 1.0 - dice.mean()


class CEDiceLoss(nn.Module):
    def __init__(self, num_classes, weight=None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight)
        self.dice = DiceLoss(num_classes)

    def forward(self, logits, target):
        return self.ce(logits, target) + self.dice(logits, target)


def build_loss(cfg, device):
    """Return a loss callable(logits, target) per cfg.train.loss."""
    num_classes = cfg.data.num_classes
    weights = cfg.get("train.class_weights")
    weight = torch.tensor(weights, dtype=torch.float32, device=device) if weights else None

    kind = cfg.train.loss
    if kind == "ce":
        return nn.CrossEntropyLoss(weight=weight)
    if kind == "dice":
        return DiceLoss(num_classes).to(device)
    if kind == "ce_dice":
        return CEDiceLoss(num_classes, weight=weight).to(device)
    raise ValueError(f"unknown train.loss '{kind}' (use ce|dice|ce_dice)")
