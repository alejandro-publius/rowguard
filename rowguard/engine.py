"""Training / evaluation / inference loops."""
from __future__ import annotations

import torch

from .metrics import SegMetrics
from .transforms import denormalize


def train_one_epoch(model, loader, optimizer, loss_fn, device, amp=False, scaler=None):
    model.train()
    use_amp = amp and device.type == "cuda"
    # Reuse a caller-provided scaler so its adaptive loss-scale persists across epochs.
    if use_amp and scaler is None:
        scaler = torch.amp.GradScaler("cuda")
    running, seen = 0.0, 0
    for img, mask, _, _ in loader:
        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda"):
                loss = loss_fn(model(img), mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss = loss_fn(model(img), mask)
            loss.backward()
            optimizer.step()
        running += loss.item() * img.size(0)
        seen += img.size(0)
    return running / max(seen, 1)


@torch.no_grad()
def evaluate(model, loader, device, num_classes, class_names=None):
    """Return the SegMetrics summary dict over ``loader``."""
    model.eval()
    metrics = SegMetrics(num_classes, class_names)
    for img, mask, _, _ in loader:
        logits = model(img.to(device, non_blocking=True))
        pred = logits.argmax(1).cpu()
        metrics.update(pred, mask)
    return metrics.summary()


@torch.no_grad()
def run_inference(model, loader, device):
    """Run the model and return a list of per-image dicts:
    {id, domain, image[H,W,3] uint8, target[H,W], pred[H,W], prob[C,H,W]}."""
    model.eval()
    outputs = []
    for img, mask, ids, domains in loader:
        logits = model(img.to(device, non_blocking=True))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(1)
        for b in range(img.size(0)):
            outputs.append(
                {
                    "id": ids[b],
                    "domain": domains[b],
                    "image": denormalize(img[b]),
                    "target": mask[b].numpy().astype("uint8"),
                    "pred": preds[b].astype("uint8"),
                    "prob": probs[b].astype("float32"),
                }
            )
    return outputs
