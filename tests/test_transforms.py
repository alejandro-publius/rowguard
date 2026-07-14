"""Joint transform behaviour, incl. the reflect-pad label fix (requires torch)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rowguard.transforms import JointTransform, imaging_corruption, random_scale_crop


def _sample(H=40, W=40):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8)
    mask = rng.integers(0, 3, size=(H, W)).astype(np.uint8)
    return image, mask


def test_scale_crop_keeps_valid_labels_when_padding():
    # force scale < 1 so padding happens; the reflect-padded mask must stay in {0,1,2}
    image, mask = _sample()
    rng = np.random.default_rng(1)
    for _ in range(20):
        img2, mask2 = random_scale_crop(image, mask, rng, size=(40, 40), scale_range=(0.6, 0.9))
        assert img2.shape == (40, 40, 3)
        assert mask2.shape == (40, 40)
        assert set(np.unique(mask2)).issubset({0, 1, 2})


def test_robust_transform_shapes_and_range():
    image, mask = _sample(48, 48)
    tf = JointTransform((32, 32), mode="robust", seed=3)
    img_t, mask_t = tf(image, mask)
    assert img_t.shape == (3, 32, 32)
    assert mask_t.shape == (32, 32)
    assert mask_t.dtype == torch.int64
    assert int(mask_t.min()) >= 0 and int(mask_t.max()) <= 2


def test_eval_transform_is_deterministic():
    image, mask = _sample()
    a = JointTransform((40, 40), mode="eval")(image, mask)[0]
    b = JointTransform((40, 40), mode="eval")(image, mask)[0]
    assert torch.allclose(a, b)


def test_imaging_corruption_darkens():
    image = np.full((16, 16, 3), 200, dtype=np.uint8)
    out = imaging_corruption(image, {"brightness": 0.5, "blur_sigma": 0.0, "jpeg_quality": 0})
    assert out.mean() < image.mean()
