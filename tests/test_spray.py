"""Spray-decision logic vs. hand-computed values (NumPy only, no torch needed)."""
import numpy as np

from rowguard.spray import (
    cell_weed_fraction,
    evaluate_spray,
    per_pixel_confidence,
    spray_decision,
)

WEED = 2


def _make_case():
    # 4x4 image, 2x2 grid -> four 2x2 cells.
    pred = np.zeros((4, 4), dtype=np.uint8)
    pred[0:2, 0:2] = WEED                 # top-left cell is fully weed
    target = np.zeros((4, 4), dtype=np.uint8)
    target[0:2, 0:2] = WEED               # 4 weed px in the top-left (sprayed) cell
    target[3, 3] = WEED                   # 1 weed px in the bottom-right (unsprayed) cell
    return pred, target


def test_cell_weed_fraction():
    pred, _ = _make_case()
    frac = cell_weed_fraction(pred, (2, 2))
    assert frac[0, 0] == 1.0
    assert frac[0, 1] == 0.0 and frac[1, 0] == 0.0 and frac[1, 1] == 0.0


def test_operating_point_without_uncertainty():
    pred, target = _make_case()
    out = [{"pred": pred, "target": target, "prob": None}]
    res = evaluate_spray(out, (2, 2), threshold=0.5)
    assert abs(res["herbicide_saved"] - 0.75) < 1e-9   # 1 of 4 cells sprayed
    assert abs(res["weed_recall"] - 0.8) < 1e-9        # 4 of 5 weed px sprayed


def test_uncertainty_forces_low_confidence_cell():
    pred, target = _make_case()
    # confident everywhere (max prob 0.9) except the bottom-right cell (max prob 0.4).
    prob = np.zeros((3, 4, 4), dtype=np.float32)
    prob[0] = 0.9
    prob[1] = 0.05
    prob[2] = 0.05
    prob[:, 2:4, 2:4] = np.array([0.4, 0.3, 0.3], dtype=np.float32)[:, None, None]
    out = [{"pred": pred, "target": target, "prob": prob}]

    res = evaluate_spray(out, (2, 2), threshold=0.5, uncertainty=True,
                         conf_metric="max_prob", conf_threshold=0.55)
    # now TL (weed) + BR (low-conf) sprayed -> 2 of 4 cells, all weed recovered
    assert abs(res["herbicide_saved"] - 0.5) < 1e-9
    assert abs(res["weed_recall"] - 1.0) < 1e-9


def test_confidence_metrics_bounds():
    prob = np.full((3, 5, 5), 1 / 3, dtype=np.float32)  # maximally uncertain
    mp = per_pixel_confidence(prob, "max_prob")
    ent = per_pixel_confidence(prob, "entropy")
    assert np.allclose(mp, 1 / 3)
    assert np.allclose(ent, 0.0, atol=1e-6)  # uniform -> zero confidence


def test_threshold_monotonicity():
    # higher weed-fraction threshold sprays no more cells -> savings non-decreasing.
    rng = np.random.default_rng(0)
    outs = []
    for _ in range(3):
        pred = rng.integers(0, 3, size=(8, 8)).astype(np.uint8)
        target = rng.integers(0, 3, size=(8, 8)).astype(np.uint8)
        outs.append({"pred": pred, "target": target, "prob": None})
    saved = [evaluate_spray(outs, (4, 4), t)["herbicide_saved"] for t in [0.0, 0.1, 0.3, 0.6]]
    assert all(saved[i] <= saved[i + 1] + 1e-9 for i in range(len(saved) - 1))
