"""Model factory (segmentation-models-pytorch, plus a torchvision DeepLabv3 option)
and checkpoint IO."""
from __future__ import annotations

import torch
import torch.nn as nn


class _TVWrapper(nn.Module):
    """Adapt torchvision segmentation models (which return a dict) to a plain logits tensor."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)["out"]


def build_model(cfg) -> nn.Module:
    """Build a segmentation model from cfg.model.{arch,encoder,pretrained}."""
    arch = cfg.model.arch
    num_classes = cfg.data.num_classes
    weights = "imagenet" if cfg.model.pretrained else None

    if arch in ("unet", "deeplabv3plus"):
        import segmentation_models_pytorch as smp

        factory = smp.Unet if arch == "unet" else smp.DeepLabV3Plus
        return factory(
            encoder_name=cfg.model.encoder,
            encoder_weights=weights,
            in_channels=3,
            classes=num_classes,
        )

    if arch == "tv_deeplabv3":
        from torchvision.models import ResNet50_Weights
        from torchvision.models.segmentation import deeplabv3_resnet50

        backbone_w = ResNet50_Weights.IMAGENET1K_V1 if cfg.model.pretrained else None
        net = deeplabv3_resnet50(
            weights=None, weights_backbone=backbone_w, num_classes=num_classes, aux_loss=False
        )
        return _TVWrapper(net)

    raise ValueError(f"unknown model.arch '{arch}' (use unet|deeplabv3plus|tv_deeplabv3)")


def save_checkpoint(model, path, meta=None) -> None:
    from .utils import ensure_dir
    from pathlib import Path

    ensure_dir(Path(path).parent)
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, path)


def load_checkpoint(model, path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return ckpt.get("meta", {})
