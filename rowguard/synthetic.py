"""Synthetic two-domain crop/weed field generator.

Produces simplified top-down field images with three per-pixel classes:
    0 = soil / background, 1 = crop, 2 = weed.

Two domains create a *genuine* distribution shift used by the OOD protocol:

    domain A  (in-distribution — train & val)
        warm brown soil, bright even light, larger crop plants (later growth stage),
        moderate weed pressure with medium-sized weeds, sharp focus.

    domain B  (out-of-distribution — test)
        greyer / darker soil, dimmer & cooler light, smaller crop seedlings
        (earlier growth stage), heavier weed pressure with *smaller* weed instances,
        and mild defocus blur.

So the A->B shift bundles four deployment-realistic changes at once — field/soil,
growth stage, illumination and blur. It is designed so a model trained only on A
loses accuracy on B (measurable mIoU drop), the failures concentrate on the small
seedlings / small weeds / low light, and targeted augmentation recovers part of the
gap. Everything is seeded and reproducible; nothing here is downloaded.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageFilter

from .utils import ensure_dir


@dataclass
class DomainParams:
    name: str
    soil_rgb: Tuple[int, int, int]
    soil_jitter: int
    brightness: float
    color_gain: Tuple[float, float, float]
    n_rows: int                       # number of crop rows across the image width
    plant_spacing: int                # vertical spacing between crop plants (px)
    crop_radius: Tuple[int, int]      # min/max crop plant radius (px)
    crop_rgb: Tuple[int, int, int]
    n_weeds: Tuple[int, int]          # min/max weed instances
    weed_radius: Tuple[int, int]      # min/max weed radius (px)
    weed_rgb: Tuple[int, int, int]
    blur_sigma: float
    noise_sigma: float


DOMAIN_A = DomainParams(
    name="A",
    soil_rgb=(120, 92, 64),
    soil_jitter=16,
    brightness=1.0,
    color_gain=(1.0, 1.0, 1.0),
    n_rows=4,
    plant_spacing=52,
    crop_radius=(13, 20),
    crop_rgb=(70, 150, 55),
    n_weeds=(6, 11),
    weed_radius=(7, 12),
    weed_rgb=(120, 165, 45),
    blur_sigma=0.0,
    noise_sigma=6.0,
)

DOMAIN_B = DomainParams(
    name="B",
    soil_rgb=(96, 96, 100),           # greyer soil (different field)
    soil_jitter=22,
    brightness=0.72,                  # dimmer / overcast
    color_gain=(0.9, 1.0, 1.18),      # cooler / bluer cast
    n_rows=4,
    plant_spacing=44,
    crop_radius=(7, 12),              # smaller seedlings (earlier growth stage)
    crop_rgb=(70, 150, 55),
    n_weeds=(12, 20),                 # heavier weed pressure
    weed_radius=(4, 8),               # smaller weed instances
    weed_rgb=(120, 165, 45),
    blur_sigma=1.1,                   # defocus
    noise_sigma=9.0,
)


def _wobbly_blob(H, W, cx, cy, radius, rng, irregularity=0.35) -> np.ndarray:
    """Boolean mask of an irregular blob centred at (cx, cy)."""
    yy, xx = np.mgrid[0:H, 0:W]
    ang = np.arctan2(yy - cy, xx - cx)
    k = int(rng.integers(3, 6))
    phase = rng.uniform(0.0, 2.0 * np.pi)
    modulated = radius * (1.0 + irregularity * np.sin(k * ang + phase))
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return dist <= modulated


def _paint(img, mask, rgb, rng, texture=18.0):
    """Paint an RGB colour (with per-pixel texture) into img where mask is True."""
    n = int(mask.sum())
    if n == 0:
        return
    base = np.array(rgb, dtype=np.float32)
    noise = rng.normal(0.0, texture, size=(n, 3)).astype(np.float32)
    img[mask] = base + noise


def render_sample(dom: DomainParams, size, rng) -> Tuple[np.ndarray, np.ndarray]:
    """Render one (image[H,W,3] uint8, label[H,W] uint8 in {0,1,2}) sample."""
    H, W = size
    img = np.zeros((H, W, 3), dtype=np.float32)
    label = np.zeros((H, W), dtype=np.uint8)

    # --- soil background: base colour + jitter + low-frequency blotches ---
    soil = np.array(dom.soil_rgb, dtype=np.float32)
    img[:] = soil + rng.normal(0.0, dom.soil_jitter, size=(H, W, 3)).astype(np.float32)
    for _ in range(rng.integers(3, 7)):
        bx, by = rng.integers(0, W), rng.integers(0, H)
        br = rng.integers(H // 6, H // 3)
        blotch = _wobbly_blob(H, W, bx, by, br, rng, irregularity=0.5)
        img[blotch] += rng.normal(0.0, 10.0, size=3).astype(np.float32)

    # --- crop plants arranged in vertical rows (soil planted in rows) ---
    row_xs = np.linspace(W / (dom.n_rows + 1), W * dom.n_rows / (dom.n_rows + 1), dom.n_rows)
    for x0 in row_xs:
        y = rng.integers(0, dom.plant_spacing)
        while y < H:
            cx = int(x0 + rng.normal(0, 6))
            cy = int(y + rng.normal(0, 6))
            r = int(rng.integers(dom.crop_radius[0], dom.crop_radius[1] + 1))
            m = _wobbly_blob(H, W, cx, cy, r, rng, irregularity=0.3)
            _paint(img, m, dom.crop_rgb, rng)
            label[m] = 1
            y += dom.plant_spacing + int(rng.normal(0, 6))

    # --- weeds scattered, biased to the inter-row gaps ---
    n_weeds = int(rng.integers(dom.n_weeds[0], dom.n_weeds[1] + 1))
    for _ in range(n_weeds):
        cx = int(rng.integers(0, W))
        cy = int(rng.integers(0, H))
        r = int(rng.integers(dom.weed_radius[0], dom.weed_radius[1] + 1))
        m = _wobbly_blob(H, W, cx, cy, r, rng, irregularity=0.45)
        _paint(img, m, dom.weed_rgb, rng, texture=14.0)
        label[m] = 2  # weed overwrites crop at the rare overlap

    # --- illumination, colour cast, sensor noise (image only; label stays crisp) ---
    img *= dom.brightness
    img *= np.array(dom.color_gain, dtype=np.float32)
    img += rng.normal(0.0, dom.noise_sigma, size=img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)

    if dom.blur_sigma > 0:
        img = np.array(
            Image.fromarray(img).filter(ImageFilter.GaussianBlur(dom.blur_sigma))
        )

    return img, label


def generate_dataset(out_dir, n_train, n_val, n_ood, size=(256, 256), seed=42) -> dict:
    """Write a synthetic dataset with images/, labels/ and split.json.

    train + val come from domain A (in-distribution); ood comes from domain B.
    Returns the split dict.
    """
    out_dir = ensure_dir(out_dir)
    img_dir = ensure_dir(out_dir / "images")
    lbl_dir = ensure_dir(out_dir / "labels")

    split = {"train": [], "val": [], "ood": [], "domain": {}, "size": list(size), "seed": seed}
    plan = (
        [("train", DOMAIN_A)] * n_train
        + [("val", DOMAIN_A)] * n_val
        + [("ood", DOMAIN_B)] * n_ood
    )
    rng = np.random.default_rng(seed)
    for idx, (split_name, dom) in enumerate(plan):
        img, label = render_sample(dom, size, rng)
        stem = f"{idx:04d}"
        Image.fromarray(img).save(img_dir / f"{stem}.png")
        Image.fromarray(label).save(lbl_dir / f"{stem}.png")  # 2D uint8 -> mode 'L'
        split[split_name].append(stem)
        split["domain"][stem] = dom.name

    with open(out_dir / "split.json", "w") as fh:
        json.dump(split, fh, indent=2)
    return split
