"""Reproducibility helpers: global seeding and per-worker DataLoader seeding."""
from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy and (if available) PyTorch RNGs.

    Note: PYTHONHASHSEED must be set before interpreter start to affect hashing, so it
    is intentionally not set here; set it in the environment for full hash determinism.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def seed_worker(worker_id: int) -> None:  # pragma: no cover - exercised only with workers>0
    """`worker_init_fn` giving each DataLoader worker a deterministic, distinct seed.

    Crucially this also re-keys the dataset's private augmentation Generator (the
    JointTransform holds its own np.random.default_rng), which the numpy-global reseed
    below does NOT touch — without this, every worker would replay an identical
    augmentation stream.
    """
    import numpy as _np
    import torch

    worker_seed = torch.initial_seed() % 2**32
    _np.random.seed(worker_seed)
    random.seed(worker_seed)

    info = torch.utils.data.get_worker_info()
    if info is not None:
        transform = getattr(info.dataset, "transform", None)
        if transform is not None and hasattr(transform, "rng"):
            transform.rng = _np.random.default_rng(worker_seed)


def torch_generator(seed: int = 42):
    """A seeded torch.Generator for DataLoader shuffling reproducibility."""
    import torch

    g = torch.Generator()
    g.manual_seed(seed)
    return g
