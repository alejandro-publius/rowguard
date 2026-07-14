"""CWFID label decoding and synthetic generator sanity (NumPy only)."""
import numpy as np

from rowguard.data import cwfid_label_from_annotation


def test_phenobench_remap():
    from rowguard.data import _PHENOBENCH_REMAP

    # PhenoBench 0..4 -> 3-class {soil,crop,weed}; partial-crop(3)->crop, partial-weed(4)->weed
    assert list(_PHENOBENCH_REMAP) == [0, 1, 2, 1, 2]


def test_cwfid_annotation_decode():
    annot = np.zeros((2, 3, 3), dtype=np.uint8)
    annot[0, 0] = (0, 0, 0)        # black -> soil
    annot[0, 1] = (0, 200, 0)      # green -> crop
    annot[0, 2] = (200, 0, 0)      # red -> weed
    annot[1, :] = (10, 12, 8)      # near-black -> soil
    label = cwfid_label_from_annotation(annot)
    assert label[0, 0] == 0
    assert label[0, 1] == 1
    assert label[0, 2] == 2
    assert (label[1] == 0).all()


def test_synthetic_generator(tmp_path):
    from rowguard.synthetic import generate_dataset

    split = generate_dataset(tmp_path, n_train=3, n_val=2, n_ood=2, size=(64, 64), seed=0)
    assert len(split["train"]) == 3 and len(split["val"]) == 2 and len(split["ood"]) == 2
    # domains: train/val are A, ood is B
    assert all(split["domain"][i] == "A" for i in split["train"] + split["val"])
    assert all(split["domain"][i] == "B" for i in split["ood"])

    from PIL import Image

    img = np.array(Image.open(tmp_path / "images" / f"{split['train'][0]}.png"))
    lbl = np.array(Image.open(tmp_path / "labels" / f"{split['train'][0]}.png").convert("L"))
    assert img.shape == (64, 64, 3)
    assert lbl.shape == (64, 64)
    assert set(np.unique(lbl)).issubset({0, 1, 2})
    assert (lbl == 2).sum() > 0  # weeds are present
