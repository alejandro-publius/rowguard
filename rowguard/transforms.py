"""Joint image+mask transforms, the OOD imaging-condition corruption, and the two
train-time augmentation pipelines (baseline vs. targeted-robustness).

Everything operates on NumPy arrays:  image uint8 [H,W,3],  mask uint8 [H,W].
Transforms are joint so geometric ops stay pixel-aligned between image and mask.
No albumentations dependency — the ops we need are implemented on PIL/NumPy so the
augmentation is fully explicit and reproducible.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------- #
#  OOD imaging-condition corruption (deterministic, used for the CWFID OOD set)
# --------------------------------------------------------------------------- #
def imaging_corruption(image: np.ndarray, params: dict) -> np.ndarray:
    """Simulate an adverse imaging condition: dimmer + cooler light, defocus, JPEG.

    Deterministic given ``params`` (no RNG) so the OOD set is fixed and reproducible.
    """
    img = image.astype(np.float32)
    img *= float(params.get("brightness", 1.0))
    img *= np.array(params.get("color_gain", [1.0, 1.0, 1.0]), dtype=np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)

    sigma = float(params.get("blur_sigma", 0.0))
    if sigma > 0:
        img = np.array(Image.fromarray(img).filter(ImageFilter.GaussianBlur(sigma)))

    q = int(params.get("jpeg_quality", 0))
    if q > 0:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        img = np.array(Image.open(buf).convert("RGB"))
    return img


# --------------------------------------------------------------------------- #
#  Geometry helpers (joint image + mask)
# --------------------------------------------------------------------------- #
def resize(image, mask, size):
    """Resize image (bilinear) and mask (nearest) to size=[H,W]."""
    H, W = size
    image = np.array(Image.fromarray(image).resize((W, H), Image.BILINEAR))
    mask = np.array(Image.fromarray(mask).resize((W, H), Image.NEAREST))
    return image, mask


def random_flip(image, mask, rng, p=0.5):
    if rng.random() < p:               # horizontal
        image, mask = image[:, ::-1], mask[:, ::-1]
    if rng.random() < p:               # vertical (valid for top-down field imagery)
        image, mask = image[::-1], mask[::-1]
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def random_scale_crop(image, mask, rng, size, scale_range=(0.8, 1.2)):
    """Random rescale then crop/pad back to ``size`` — injects scale variation."""
    H, W = size
    s = rng.uniform(*scale_range)
    nh, nw = max(1, int(H * s)), max(1, int(W * s))
    image = np.array(Image.fromarray(image).resize((nw, nh), Image.BILINEAR))
    mask = np.array(Image.fromarray(mask).resize((nw, nh), Image.NEAREST))

    # pad if smaller than target; pad image AND mask with reflect so the mirrored
    # foreground pixels keep their correct labels (constant-0 padding would mislabel
    # mirrored crop/weed as soil).
    ph, pw = max(0, H - nh), max(0, W - nw)
    if ph or pw:
        image = np.pad(image, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        mask = np.pad(mask, ((0, ph), (0, pw)), mode="reflect")
    nh, nw = image.shape[:2]
    top = int(rng.integers(0, nh - H + 1))
    left = int(rng.integers(0, nw - W + 1))
    image = image[top:top + H, left:left + W]
    mask = mask[top:top + H, left:left + W]
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


# --------------------------------------------------------------------------- #
#  Photometric helpers (image only)
# --------------------------------------------------------------------------- #
def color_jitter(image, rng, brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05):
    pil = Image.fromarray(image)
    if brightness:
        pil = ImageEnhance.Brightness(pil).enhance(1 + rng.uniform(-brightness, brightness))
    if contrast:
        pil = ImageEnhance.Contrast(pil).enhance(1 + rng.uniform(-contrast, contrast))
    if saturation:
        pil = ImageEnhance.Color(pil).enhance(1 + rng.uniform(-saturation, saturation))
    img = np.array(pil)
    if hue:  # rotate hue via skimage HSV round-trip (float, no deprecated PIL mode)
        from skimage.color import hsv2rgb, rgb2hsv

        hsv = rgb2hsv(img)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-hue, hue)) % 1.0
        img = (hsv2rgb(hsv) * 255.0).clip(0, 255).astype(np.uint8)
    return img


def random_blur(image, rng, max_sigma=1.5, p=0.5):
    if rng.random() < p:
        sigma = rng.uniform(0.2, max_sigma)
        image = np.array(Image.fromarray(image).filter(ImageFilter.GaussianBlur(sigma)))
    return image


def random_gamma(image, rng, gamma_range=(0.7, 1.4), p=0.5):
    if rng.random() < p:
        g = rng.uniform(*gamma_range)
        image = (((image / 255.0) ** g) * 255.0).clip(0, 255).astype(np.uint8)
    return image


# --------------------------------------------------------------------------- #
#  Normalisation / tensor conversion
# --------------------------------------------------------------------------- #
def normalize_to_tensor(image, mask):
    """image uint8 [H,W,3] -> float tensor [3,H,W] (ImageNet-normalised);
    mask uint8 [H,W] -> long tensor [H,W]."""
    import torch

    img = image.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    img = np.ascontiguousarray(img.transpose(2, 0, 1))
    return torch.from_numpy(img), torch.from_numpy(mask.astype(np.int64))


def denormalize(tensor) -> np.ndarray:
    """Inverse of normalize_to_tensor for a [3,H,W] tensor -> uint8 [H,W,3]."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = (img * IMAGENET_STD + IMAGENET_MEAN) * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
#  Pipelines
# --------------------------------------------------------------------------- #
class JointTransform:
    """Configurable joint transform.

    mode:
        'eval'     -> resize + normalize only.
        'baseline' -> light geometric aug (flips) + resize + normalize.
        'robust'   -> targeted robustness aug (color jitter, blur, gamma, scale,
                      flips) that specifically counters the OOD shift, + normalize.
    """

    def __init__(self, size, mode="eval", seed=0):
        self.size = size
        self.mode = mode
        self.rng = np.random.default_rng(seed)

    def __call__(self, image, mask):
        if self.mode in ("baseline", "robust"):
            image, mask = random_flip(image, mask, self.rng)
        if self.mode == "robust":
            image, mask = random_scale_crop(image, mask, self.rng, self.size)
            image = color_jitter(image, self.rng)
            image = random_gamma(image, self.rng)
            image = random_blur(image, self.rng)
        image, mask = resize(image, mask, self.size)
        return normalize_to_tensor(image, mask)


def build_transform(size, mode, seed=0) -> JointTransform:
    return JointTransform(size, mode=mode, seed=seed)
