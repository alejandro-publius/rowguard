"""Metric correctness vs. hand-computed values (NumPy only, no torch needed)."""
import numpy as np

from rowguard.metrics import SegMetrics


def test_perfect_prediction():
    m = SegMetrics(3, ["soil", "crop", "weed"])
    target = np.array([[0, 1], [2, 0]])
    m.update(target.copy(), target)
    s = m.summary()
    assert s["miou"] == 1.0
    assert s["mdice"] == 1.0
    assert s["pixel_acc"] == 1.0
    assert all(v == 1.0 for v in s["iou"].values())


def test_known_confusion():
    # target vs pred chosen so the IoUs are computable by hand.
    target = np.array([[0, 1], [2, 0]])
    pred = np.array([[0, 1], [0, 0]])
    m = SegMetrics(3, ["soil", "crop", "weed"])
    m.update(pred, target)
    s = m.summary()
    # soil: inter=2, union=3 -> 2/3 ; crop: 1.0 ; weed: 0.0
    assert abs(s["iou"]["soil"] - 2 / 3) < 1e-9
    assert s["iou"]["crop"] == 1.0
    assert s["iou"]["weed"] == 0.0
    assert abs(s["miou"] - (2 / 3 + 1 + 0) / 3) < 1e-9
    assert abs(s["pixel_acc"] - 0.75) < 1e-9
    # dice soil = 2*2/(2+3)=0.8
    assert abs(s["dice"]["soil"] - 0.8) < 1e-9


def test_absent_class_is_nan_and_excluded():
    # only classes 0 and 1 ever appear; class 2 must be NaN and dropped from mIoU.
    target = np.array([[0, 1], [1, 0]])
    m = SegMetrics(3, ["soil", "crop", "weed"])
    m.update(target.copy(), target)
    s = m.summary()
    assert s["iou"]["weed"] is None
    assert s["miou"] == 1.0  # mean over the two present classes


def test_accumulation_across_updates():
    m = SegMetrics(2)
    m.update(np.array([0, 0]), np.array([0, 1]))
    m.update(np.array([1, 1]), np.array([1, 0]))
    # cm: [[1,1],[1,1]] -> each class iou = 1/3
    iou = m.per_class_iou()
    assert abs(iou[0] - 1 / 3) < 1e-9 and abs(iou[1] - 1 / 3) < 1e-9
