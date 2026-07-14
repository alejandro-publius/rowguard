"""End-to-end smoke: data -> model forward -> one training step (requires torch)."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

from rowguard.cli import _DEFAULT_CONFIG  # noqa: E402
from rowguard.config import load_config  # noqa: E402
from rowguard.data import build_dataloaders  # noqa: E402
from rowguard.engine import evaluate, train_one_epoch  # noqa: E402
from rowguard.losses import build_loss  # noqa: E402
from rowguard.model import build_model  # noqa: E402
from rowguard.seed import set_seed  # noqa: E402


def _tiny_cfg(tmp_path):
    sets = [
        f"data.synthetic_dir={tmp_path}",
        "data.dataset=synthetic",
        "data.image_size=[64, 64]",
        "data.synthetic.n_train=4",
        "data.synthetic.n_val=2",
        "data.synthetic.n_ood=2",
        "model.pretrained=false",
        "model.encoder=resnet18",
        "train.batch_size=2",
        "train.num_workers=0",
        "train.epochs=1",
        "device=cpu",
    ]
    return load_config(str(_DEFAULT_CONFIG), sets=sets)


def test_dataloader_shapes(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    set_seed(cfg.seed)
    loaders, meta = build_dataloaders(cfg)
    assert set(loaders) == {"train", "val", "id_ref", "ood"}
    img, mask, ids, domains = next(iter(loaders["train"]))
    assert img.shape[1:] == (3, 64, 64)
    assert mask.shape[1:] == (64, 64)
    assert mask.dtype == torch.int64
    assert int(mask.min()) >= 0 and int(mask.max()) <= 2
    assert meta["n_train"] == 4 and meta["n_ood"] == 2


def test_forward_and_train_step(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    set_seed(cfg.seed)
    device = torch.device("cpu")
    loaders, _ = build_dataloaders(cfg)
    model = build_model(cfg).to(device)

    img, _, _, _ = next(iter(loaders["train"]))
    with torch.no_grad():
        out = model(img.to(device))
    assert out.shape == (img.shape[0], 3, 64, 64)

    loss_fn = build_loss(cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = train_one_epoch(model, loaders["train"], opt, loss_fn, device)
    assert loss > 0

    summary = evaluate(model, loaders["val"], device, cfg.data.num_classes, list(cfg.data.class_names))
    assert 0.0 <= summary["pixel_acc"] <= 1.0
