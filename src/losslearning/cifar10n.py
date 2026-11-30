"""CIFAR-10N: CIFAR-10 training images with real human annotation noise.

Wei et al., "Learning with Noisy Labels Revisited: A Study Using Real-World Human
Annotations", ICLR 2022. Label file: github.com/UCSC-REAL/cifar-10-100n.

Protocol (fixed here, not tuned per method):
- the 50k CIFAR-10 training images are split 90/10 into train/validation, stratified
  by the chosen noisy label set; the validation split keeps the NOISY labels, as
  a practitioner would have, and is only logged (final-epoch evaluation, no selection);
- the 10k CIFAR-10 test set with its clean labels is the held-out evaluation;
- clean training labels are never seen by training; they are used afterwards only
  to score how well each method's per-example signals detect the real label errors.
"""

import json
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .models import LossLearningNet
from .training import LossLearningTrainer, TrainingConfig

HUMAN_URL = "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-10_human.pt"
LABEL_SETS = {
    "aggre": "aggre_label",
    "random1": "random_label1",
    "random2": "random_label2",
    "random3": "random_label3",
    "worst": "worse_label",
}
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)


def load_cifar10n(root="data", npz=None, human=None, download=False):
    """Return uint8 NHWC images, clean labels and the CIFAR-10N noisy label sets.

    Either ``npz`` (arrays x_train, y_train, x_test, y_test plus noisy label arrays)
    or torchvision's CIFAR10 under ``root`` plus the CIFAR-10N ``human`` file is used.
    The CIFAR-10N clean labels must match the training labels exactly, which checks
    that images and noisy labels are in the same order.
    """
    root = Path(root)
    if npz is not None:
        d = np.load(npz)
        x, y, xt, yt = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
        noisy = {k: d[v] for k, v in LABEL_SETS.items() if v in d}
    else:
        from torchvision import datasets

        train = datasets.CIFAR10(root=root, train=True, download=download)
        test = datasets.CIFAR10(root=root, train=False, download=download)
        x, y = train.data, np.asarray(train.targets)
        xt, yt = test.data, np.asarray(test.targets)
        human = Path(human or root / "CIFAR-10_human.pt")
        if not human.exists():
            if not download:
                raise FileNotFoundError(f"{human} missing; set download: true or fetch {HUMAN_URL}")
            human.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(HUMAN_URL, human)
        h = torch.load(human, weights_only=False)
        if not np.array_equal(np.asarray(h["clean_label"]), y):
            raise ValueError("CIFAR-10N clean labels do not match the CIFAR-10 training order")
        noisy = {k: np.asarray(h[v]) for k, v in LABEL_SETS.items()}
    if x.shape[1:] != (32, 32, 3) or x.dtype != np.uint8:
        raise ValueError("expected uint8 images of shape (N, 32, 32, 3)")
    return x, y.astype(np.int64), xt, yt.astype(np.int64), noisy


def to_tensor(x):
    return ((torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255) - MEAN) / STD


class TensorImages(Dataset):
    """In-memory normalized images yielding (x, label, dense_id, group_id).

    With ``augment`` each item gets a random 4-pixel-padded crop and horizontal flip.
    Reference and evaluation loaders must use ``augment=False``.
    """

    def __init__(self, images, labels, augment=False, seed=0):
        self.images, self.labels = images, torch.as_tensor(labels, dtype=torch.long)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.images[i]
        if self.augment:
            dx, dy = self.rng.integers(0, 9, size=2)
            x = F.pad(x, (4, 4, 4, 4), mode="reflect")[:, dy : dy + 32, dx : dx + 32]
            if self.rng.random() < 0.5:
                x = x.flip(2)
        return x, int(self.labels[i]), i, i


@torch.no_grad()
def per_example_loss(model, loader, device):
    model.eval()
    out = []
    for x, y, *_ in loader:
        out.append(F.cross_entropy(model(x.to(device)), y.to(device), reduction="none").cpu())
    return torch.cat(out).numpy()


def detection_metrics(score, is_noisy, prefix):
    """How well a per-example score (higher = more suspicious) ranks real label errors."""
    score = np.asarray(score, dtype=float)
    if not np.isfinite(score).all() or is_noisy.all() or not is_noisy.any():
        return {f"{prefix}_auroc": None, f"{prefix}_auprc": None}
    return {
        f"{prefix}_auroc": float(roc_auc_score(is_noisy, score)),
        f"{prefix}_auprc": float(average_precision_score(is_noisy, score)),
    }


def stratified_subset(indices, labels, limit, seed):
    if limit is None or limit >= len(indices):
        return indices
    return train_test_split(indices, train_size=limit, stratify=labels[indices], random_state=seed)[
        0
    ]


def run_cifar10n_benchmark(config):
    from .experiments import METHODS, classification_metrics, git_commit, new_output

    x_all, clean, x_test_np, y_test, noisy_sets = load_cifar10n(
        config.get("root", "data"),
        config.get("npz"),
        config.get("human"),
        config.get("download", False),
    )
    images, test_images = to_tensor(x_all), to_tensor(x_test_np)
    test_idx = np.arange(len(y_test))
    output = new_output(config, "cifar10n")
    rows = []
    for label_set in config.get("label_sets", ["aggre"]):
        observed_all = noisy_sets[label_set]
        for seed in config["seeds"]:
            train_idx, val_idx = train_test_split(
                np.arange(len(clean)), test_size=0.1, stratify=observed_all, random_state=seed
            )
            train_idx = stratified_subset(train_idx, observed_all, config.get("train_limit"), seed)
            val_idx = stratified_subset(val_idx, observed_all, config.get("validation_limit"), seed)
            test_idx = stratified_subset(
                np.arange(len(y_test)), y_test, config.get("test_limit"), seed
            )
            observed = observed_all[train_idx]
            is_noisy = observed != clean[train_idx]
            for method in config["methods"]:
                folder = output / f"{label_set}-{method}-seed{seed}"
                folder.mkdir()
                torch.manual_seed(seed)
                np.random.seed(seed)
                params = dict(config["model"])
                params.update(METHODS[method])
                options = dict(config.get("trainer_options", {}))
                options.update(params.pop("trainer_options", {}))
                device = params.get("device", "auto")
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                model = LossLearningNet(
                    (3, 32, 32),
                    10,
                    encoder=params.get("encoder", "cnn_large"),
                    embedding_dim=params.get("embedding_dim", 64),
                    n_prototypes=params.get("n_prototypes", 16),
                    head=params.get("head", "linear"),
                )
                cfg = TrainingConfig(
                    epochs=params.get("epochs", 30),
                    seed=seed,
                    adaptive=params.get("adaptive_loss", True),
                    **options,
                )
                trainer = LossLearningTrainer(model, observed, cfg, device)
                batch = params.get("batch_size", 128)
                train_images = images[train_idx]
                data = TensorImages(train_images, observed, config.get("augment", True), seed)
                loader = DataLoader(
                    data,
                    batch_size=batch,
                    shuffle=True,
                    generator=torch.Generator().manual_seed(seed),
                )
                ref = DataLoader(TensorImages(train_images, observed), batch_size=512)
                val = DataLoader(
                    TensorImages(images[val_idx], observed_all[val_idx]), batch_size=512
                )
                test = DataLoader(
                    TensorImages(test_images[test_idx], y_test[test_idx]), batch_size=512
                )
                start = time.perf_counter()
                trainer.fit(loader, ref, val)
                elapsed = time.perf_counter() - start
                pred = []
                with torch.no_grad():
                    for xb, *_ in test:
                        pred.extend(model(xb.to(device)).argmax(1).cpu().tolist())
                loss = per_example_loss(model, ref, device)
                train_pred = []
                with torch.no_grad():
                    for xb, *_ in ref:
                        train_pred.extend(model(xb.to(device)).argmax(1).cpu().tolist())
                train_pred = np.asarray(train_pred)
                row = dict(
                    dataset="cifar10n",
                    label_set=label_set,
                    method=method,
                    seed=seed,
                    noise_rate=float(is_noisy.mean()),
                    runtime_seconds=elapsed,
                    parameters=sum(p.numel() for p in model.parameters()),
                    train_size=len(data),
                    validation_size=len(val_idx),
                    test_size=len(test_idx),
                    epochs=cfg.epochs,
                    mean_q=float(trainer.controller.q.mean()),
                    mean_q_noisy=float(trainer.controller.q[torch.from_numpy(is_noisy)].mean()),
                    mean_q_clean=float(trainer.controller.q[torch.from_numpy(~is_noisy)].mean()),
                    fallback_fraction=trainer.history[-1]["fallback_fraction"],
                    controller_seen_fraction=float(trainer.controller.seen.float().mean()),
                    validation_accuracy_noisy=trainer.history[-1]["validation_accuracy"],
                    # Fraction of mislabeled training examples the model fits to the WRONG
                    # observed label (memorization) vs. recovers to the true label.
                    memorized_noisy=float((train_pred[is_noisy] == observed[is_noisy]).mean()),
                    recovered_noisy=float(
                        (train_pred[is_noisy] == clean[train_idx][is_noisy]).mean()
                    ),
                    **detection_metrics(loss, is_noisy, "loss_detect"),
                    **(
                        detection_metrics(
                            trainer.controller.scores.numpy(), is_noisy, "controller_detect"
                        )
                        if cfg.adaptive
                        else {}
                    ),
                    **classification_metrics(y_test[test_idx], pred),
                )
                meta = dict(
                    **row,
                    config=asdict(cfg),
                    architecture=str(model),
                    device=device,
                    torch_version=torch.__version__,
                    git_commit=git_commit(),
                    augment=config.get("augment", True),
                    optimizer="AdamW",
                    scheduler=None,
                )
                (folder / "metrics.json").write_text(json.dumps(meta, indent=2))
                (folder / "history.json").write_text(json.dumps(trainer.history, indent=2))
                np.savez_compressed(
                    folder / "split.npz",
                    train_ids=train_idx,
                    val_ids=val_idx,
                    test_ids=test_idx,
                    observed_labels=observed,
                    noise_mask=is_noisy,
                    predictions=pred,
                    final_loss=loss,
                    q=trainer.controller.q.numpy(),
                    score=trainer.controller.scores.numpy(),
                )
                rows.append(row)
                frame = pd.DataFrame(rows)
                frame.drop(columns=["recall", "confusion_matrix"]).to_csv(
                    output / "summary.csv", index=False
                )
                print(
                    f"cifar10n {label_set} {method} seed={seed} "
                    f"acc={row['accuracy']:.4f} loss_auroc={row['loss_detect_auroc']:.3f} "
                    f"ctrl_auroc={row.get('controller_detect_auroc')} t={elapsed:.0f}s",
                    flush=True,
                )
    print(f"RESULTS: {output}", flush=True)
    return output
