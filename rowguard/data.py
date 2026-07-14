"""Datasets, splits, OOD construction and dataloaders.

Supports two sources behind one Dataset:
  * synthetic  — the two-domain generator (rowguard.synthetic)
  * cwfid      — the Crop/Weed Field Image Dataset (images/, masks/, annotations/,
                 train_test_split.yaml). 3-class labels are decoded from the
                 colour-coded annotation PNGs (green=crop, red=weed, else soil).

Three splits are always produced — train, in-distribution val, and a held-out OOD
test — plus an ``id_ref`` split (the in-distribution reference matched to OOD, used
to attribute the robustness drop). Each item yields:
    (image[3,H,W] float, mask[H,W] long, id:str, domain:str)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .seed import seed_worker, torch_generator
from .synthetic import generate_dataset
from .transforms import build_transform, imaging_corruption


# --------------------------------------------------------------------------- #
#  Label decoding
# --------------------------------------------------------------------------- #
def cwfid_label_from_annotation(annotation_rgb: np.ndarray) -> np.ndarray:
    """Decode a CWFID colour annotation into a 3-class mask {0:soil,1:crop,2:weed}.

    Green pixels -> crop, red pixels -> weed, everything else -> soil.
    """
    r = annotation_rgb[..., 0].astype(np.int16)
    g = annotation_rgb[..., 1].astype(np.int16)
    b = annotation_rgb[..., 2].astype(np.int16)
    label = np.zeros(annotation_rgb.shape[:2], dtype=np.uint8)
    crop = (g > 60) & (g >= r) & (g >= b)
    weed = (r > 60) & (r > g) & (r >= b)
    label[crop] = 1
    label[weed] = 2  # red wins over green at any (rare) overlap
    return label


# --------------------------------------------------------------------------- #
#  Dataset
# --------------------------------------------------------------------------- #
class RowGuardDataset(Dataset):
    def __init__(self, items, transform, corruption=None):
        # items: list of dicts with keys: image, (label|annotation), source, id, domain
        self.items = items
        self.transform = transform
        self.corruption = corruption

    def __len__(self):
        return len(self.items)

    def _load(self, it):
        image = np.array(Image.open(it["image"]).convert("RGB"))
        if it["source"] == "cwfid":
            annot = np.array(Image.open(it["annotation"]).convert("RGB"))
            mask = cwfid_label_from_annotation(annot)
        elif it["source"] == "phenobench":
            sem = np.array(Image.open(it["label"]).convert("L")).astype(np.uint8)
            mask = _PHENOBENCH_REMAP[np.clip(sem, 0, len(_PHENOBENCH_REMAP) - 1)]
        else:  # 'folder' (synthetic / generic label PNG in {0,1,2})
            mask = np.array(Image.open(it["label"]).convert("L")).astype(np.uint8)
        return image, mask

    def __getitem__(self, i):
        it = self.items[i]
        image, mask = self._load(it)
        if self.corruption is not None:
            image = imaging_corruption(image, self.corruption)
        img_t, mask_t = self.transform(image, mask)
        return img_t, mask_t, it["id"], it["domain"]


# --------------------------------------------------------------------------- #
#  Split construction
# --------------------------------------------------------------------------- #
def resolve_ood_mode(cfg) -> str:
    mode = cfg.data.ood_mode
    if mode == "auto":
        return "domain" if cfg.data.dataset == "synthetic" else "corruption"
    if mode == "domain" and cfg.data.dataset != "synthetic":
        print(f"[rowguard] {cfg.data.dataset} has no built-in field/stage split; "
              "using corruption OOD.")
        return "corruption"
    return mode


# PhenoBench semantic ids -> 3-class {0:soil, 1:crop, 2:weed}.
# PhenoBench labels: 0 soil, 1 crop, 2 weed, 3 partial-crop, 4 partial-weed.
_PHENOBENCH_REMAP = np.array([0, 1, 2, 1, 2], dtype=np.uint8)


def _synthetic_items(cfg):
    import json

    root = Path(cfg.data.synthetic_dir)
    split_file = root / "split.json"
    s = cfg.get("data.synthetic", {})
    want = dict(
        n_train=s.get("n_train", 64),
        n_val=s.get("n_val", 16),
        n_ood=s.get("n_ood", 24),
        size=list(cfg.data.image_size),
    )

    def _matches(sp):
        if not (
            sp.get("size") == want["size"]
            and sp.get("seed") == cfg.seed
            and len(sp.get("train", [])) == want["n_train"]
            and len(sp.get("val", [])) == want["n_val"]
            and len(sp.get("ood", [])) == want["n_ood"]
        ):
            return False
        # a listed image file must actually exist (guards against a half-deleted cache)
        ids = sp.get("train", []) + sp.get("ood", [])
        return not ids or (root / "images" / f"{ids[0]}.png").exists()

    regenerate = True
    if split_file.exists():
        split = json.loads(split_file.read_text())
        regenerate = not _matches(split)
    if regenerate:
        generate_dataset(
            root, n_train=want["n_train"], n_val=want["n_val"], n_ood=want["n_ood"],
            size=tuple(cfg.data.image_size), seed=cfg.seed,
        )
        split = json.loads(split_file.read_text())

    def make(ids):
        out = []
        for i in ids:
            out.append(
                {
                    "image": str(root / "images" / f"{i}.png"),
                    "label": str(root / "labels" / f"{i}.png"),
                    "source": "folder",
                    "id": i,
                    "domain": split["domain"][i],
                }
            )
        return out

    return make(split["train"]), make(split["val"]), make(split["ood"])


def _cwfid_items(cfg):
    root = Path(cfg.data.cwfid_dir)
    split_path = root / "train_test_split.yaml"
    if not split_path.exists():
        raise FileNotFoundError(
            f"CWFID not found at {root}. Run: python scripts/download_cwfid.py"
        )
    split = yaml.safe_load(split_path.read_text())

    def make(ids):
        out = []
        for i in ids:
            stem = f"{int(i):03d}"
            out.append(
                {
                    "image": str(root / "images" / f"{stem}_image.png"),
                    "annotation": str(root / "annotations" / f"{stem}_annotation.png"),
                    "source": "cwfid",
                    "id": stem,
                    "domain": "cwfid",
                }
            )
        return out

    train_ids = list(split["train"])
    test_ids = list(split["test"])
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(train_ids)
    n_val = max(1, int(round(len(train_ids) * cfg.data.val_fraction)))
    val_ids, tr_ids = train_ids[:n_val], train_ids[n_val:]
    return make(tr_ids), make(val_ids), make(test_ids)


def _phenobench_items(cfg):
    """PhenoBench loader (larger option). Expects the standard layout:
        <phenobench_dir>/{train,val}/images/*.png and .../semantics/*.png
    train is split into train/val (in-distribution); the official val split is used as
    the OOD reference (clean id_ref + corrupted ood).
    """
    root = Path(cfg.data.phenobench_dir)
    if not (root / "train" / "images").exists():
        raise FileNotFoundError(
            f"PhenoBench not found at {root}. Download it from https://www.phenobench.org "
            "and point data.phenobench_dir at the extracted folder "
            "(expects train/images, train/semantics, val/images, val/semantics)."
        )

    def make(split_dir):
        img_dir = root / split_dir / "images"
        sem_dir = root / split_dir / "semantics"
        out = []
        for img in sorted(img_dir.glob("*.png")):
            out.append(
                {
                    "image": str(img),
                    "label": str(sem_dir / img.name),
                    "source": "phenobench",
                    "id": img.stem,
                    "domain": "phenobench",
                }
            )
        return out

    train_all = make("train")
    test_items = make("val")
    rng = np.random.default_rng(cfg.seed)
    idx = np.arange(len(train_all))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(train_all) * cfg.data.val_fraction)))
    val_items = [train_all[i] for i in idx[:n_val]]
    train_items = [train_all[i] for i in idx[n_val:]]
    return train_items, val_items, test_items


def build_datasets(cfg) -> dict:
    """Return {'train','val','id_ref','ood'} datasets and a metadata dict."""
    size = tuple(cfg.data.image_size)
    train_tf = build_transform(size, cfg.train.augment, seed=cfg.seed)
    eval_tf = build_transform(size, "eval", seed=cfg.seed)
    ood_mode = resolve_ood_mode(cfg)
    corruption = cfg.get("data.ood_corruption", {}) if ood_mode == "corruption" else None

    if cfg.data.dataset == "synthetic":
        train_items, val_items, ood_domain_items = _synthetic_items(cfg)
        if ood_mode == "domain":
            ood_items, ood_corr = ood_domain_items, None
            id_ref_items = val_items
            ood_desc = (
                "synthetic domain B: different soil/field, earlier growth stage "
                "(smaller seedlings), dimmer+cooler light, heavier & smaller weeds, defocus blur"
            )
        else:  # corruption on the in-distribution val images
            ood_items, ood_corr = val_items, corruption
            id_ref_items = val_items
            ood_desc = f"synthetic val under imaging corruption {corruption}"
    elif cfg.data.dataset == "cwfid":
        train_items, val_items, test_items = _cwfid_items(cfg)
        ood_items, ood_corr = test_items, corruption
        id_ref_items = test_items  # clean CWFID test, matched content to the OOD set
        ood_desc = (
            "CWFID held-out test images under adverse imaging conditions "
            f"{corruption} (dimmer+cooler light, defocus blur, JPEG)"
        )
    elif cfg.data.dataset == "phenobench":
        train_items, val_items, test_items = _phenobench_items(cfg)
        ood_items, ood_corr = test_items, corruption
        id_ref_items = test_items  # clean PhenoBench val, matched content to the OOD set
        ood_desc = (
            "PhenoBench official val split under adverse imaging conditions "
            f"{corruption} (dimmer+cooler light, defocus blur, JPEG)"
        )
    else:
        raise ValueError(
            f"unknown data.dataset '{cfg.data.dataset}' (use synthetic|cwfid|phenobench)"
        )

    datasets = {
        "train": RowGuardDataset(train_items, train_tf),
        "val": RowGuardDataset(val_items, eval_tf),
        "id_ref": RowGuardDataset(id_ref_items, eval_tf),
        "ood": RowGuardDataset(ood_items, eval_tf, corruption=ood_corr),
    }
    meta = {
        "dataset": cfg.data.dataset,
        "ood_mode": ood_mode,
        "ood_description": ood_desc,
        "n_train": len(train_items),
        "n_val": len(val_items),
        "n_id_ref": len(id_ref_items),
        "n_ood": len(ood_items),
    }
    return datasets, meta


def build_dataloaders(cfg):
    """Return (loaders dict, meta dict). Train loader shuffles reproducibly."""
    datasets, meta = build_datasets(cfg)
    nw = cfg.train.num_workers
    common = dict(
        num_workers=nw,
        worker_init_fn=seed_worker if nw > 0 else None,
        pin_memory=False,
    )
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=cfg.train.batch_size,
            shuffle=True,
            drop_last=False,
            generator=torch_generator(cfg.seed),
            **common,
        ),
    }
    for name in ("val", "id_ref", "ood"):
        loaders[name] = DataLoader(
            datasets[name], batch_size=cfg.train.batch_size, shuffle=False, **common
        )
    return loaders, meta
