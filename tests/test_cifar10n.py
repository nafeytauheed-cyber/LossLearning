import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from losslearning import LossLearningNet
from losslearning.cifar10n import (
    TensorImages,
    detection_metrics,
    load_cifar10n,
    run_cifar10n_benchmark,
    to_tensor,
)
from losslearning.losses import elr_loss
from losslearning.training import LossLearningTrainer, TrainingConfig


def fake_npz(path, n=200, n_test=60, seed=0):
    rng = np.random.default_rng(seed)
    y = np.tile(np.arange(10), n // 10)
    yt = np.tile(np.arange(10), n_test // 10)
    x = rng.integers(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)
    xt = rng.integers(0, 256, size=(n_test, 32, 32, 3), dtype=np.uint8)
    x[np.arange(n), :, :, 0] = (y * 25)[:, None, None]  # learnable class signal
    xt[np.arange(n_test), :, :, 0] = (yt * 25)[:, None, None]
    worse = y.copy()
    flip = rng.random(n) < 0.3
    worse[flip] = (y[flip] + 1) % 10
    np.savez(
        path, x_train=x, y_train=y, x_test=xt, y_test=yt, aggre_label=y.copy(), worse_label=worse
    )
    return y, worse


def test_elr_loss_updates_targets_and_matches_definition():
    torch.manual_seed(0)
    logits = torch.randn(6, 4, requires_grad=True)
    y = torch.tensor([0, 1, 2, 3, 0, 1])
    ids = torch.tensor([5, 4, 3, 2, 1, 0])
    targets = torch.zeros(8, 4)
    loss = elr_loss(logits, y, ids, targets, lam=3.0, beta=0.7)
    p = logits.detach().softmax(1).clamp(1e-4, 1 - 1e-4)
    t = 0.3 * p / p.sum(1, keepdim=True)
    torch.testing.assert_close(targets[ids], t)
    assert targets[6:].abs().sum() == 0
    expected = (
        torch.nn.functional.cross_entropy(logits.detach(), y)
        + 3.0 * torch.log(1 - (t * p).sum(1)).mean()
    )
    torch.testing.assert_close(loss.detach(), expected)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_elr_trainer_and_checkpoint(tmp_path):
    torch.manual_seed(0)
    X = torch.randn(64, 2)
    y = (X[:, 0] > 0).long()
    ids = torch.arange(64)
    data = TensorDataset(X, y, ids, ids)
    model = LossLearningNet((2,), 2, hidden_dim=8, embedding_dim=4)
    cfg = TrainingConfig(epochs=2, adaptive=False, loss="elr", bank_size=8, min_neighbors=1)
    trainer = LossLearningTrainer(model, y, cfg)
    trainer.fit(DataLoader(data, batch_size=16, shuffle=True, generator=torch.Generator()), None)
    assert trainer.elr_targets.shape == (64, 2) and trainer.elr_targets.sum() > 0
    trainer.save_checkpoint(tmp_path / "t.pt")
    other = LossLearningTrainer(LossLearningNet((2,), 2, hidden_dim=8, embedding_dim=4), y, cfg)
    other.load_checkpoint(tmp_path / "t.pt")
    torch.testing.assert_close(other.elr_targets, trainer.elr_targets)
    with pytest.raises(ValueError):
        TrainingConfig(adaptive=True, loss="elr").validate()


def test_cnn_large_shapes():
    for head in ("linear", "potential"):
        model = LossLearningNet((3, 32, 32), 10, encoder="cnn_large", embedding_dim=16, head=head)
        assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_loader_and_dataset(tmp_path):
    y, worse = fake_npz(tmp_path / "c.npz")
    x, clean, xt, yt, noisy = load_cifar10n(npz=tmp_path / "c.npz")
    np.testing.assert_array_equal(clean, y)
    np.testing.assert_array_equal(noisy["worst"], worse)
    assert set(noisy) == {"aggre", "worst"}
    images = to_tensor(x)
    assert images.shape == (200, 3, 32, 32) and images.dtype == torch.float32
    plain = TensorImages(images, noisy["worst"])
    item = plain[7]
    assert item[1:] == (int(worse[7]), 7, 7)
    torch.testing.assert_close(item[0], images[7])
    aug = TensorImages(images, noisy["worst"], augment=True, seed=1)
    assert aug[7][0].shape == (3, 32, 32)


def test_detection_metrics():
    m = detection_metrics([0.1, 0.2, 0.9, 0.8], np.array([0, 0, 1, 1], bool), "x")
    assert m == {"x_auroc": 1.0, "x_auprc": 1.0}
    assert detection_metrics([1, 2], np.array([0, 0], bool), "x")["x_auroc"] is None


def test_end_to_end_benchmark(tmp_path):
    fake_npz(tmp_path / "c.npz")
    config = dict(
        dataset="cifar10n",
        npz=str(tmp_path / "c.npz"),
        output=str(tmp_path / "runs"),
        seeds=[0],
        label_sets=["worst"],
        methods=["ce", "elr", "full"],
        model=dict(encoder="cnn", epochs=2, batch_size=32, embedding_dim=8, n_prototypes=4),
        trainer_options=dict(
            warmup=1,
            ramp_epochs=1,
            refresh_epochs=1,
            bank_size=20,
            confidence=0.0,
            stability_filter=False,
            min_neighbors=1,
        ),
    )
    out = run_cifar10n_benchmark(config)
    frame = pd.read_csv(out / "summary.csv")
    assert list(frame.method) == ["ce", "elr", "full"]
    assert frame.noise_rate.between(0.1, 0.5).all()
    assert frame.loc[frame.method == "full", "controller_detect_auroc"].notna().all()
    meta = json.loads((out / "worst-full-seed0" / "metrics.json").read_text())
    assert meta["train_size"] == 180 and meta["test_size"] == 60
    split = np.load(out / "worst-full-seed0" / "split.npz")
    assert len(np.intersect1d(split["train_ids"], split["val_ids"])) == 0
