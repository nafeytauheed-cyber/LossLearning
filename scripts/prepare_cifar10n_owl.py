"""Build data/cifar10n/cifar10n.npz from the Owl CIFAR-10 mirror (github.com/owlbarn/owl_dataset).

Only needed when the official CIFAR-10 server is unreachable; otherwise use
``download: true`` in the config. The mirror stores OCaml big-endian float32
arrays in the original batch order, with pixels in channel-first (C, H, W) layout
despite the (N, 32, 32, 3) shape in its header. The script verifies the result:
CIFAR-10N's clean labels must match the training labels exactly.

    git clone --depth 1 https://github.com/owlbarn/owl_dataset
    curl -LO https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-10_human.pt
    python scripts/prepare_cifar10n_owl.py owl_dataset CIFAR-10_human.pt data/cifar10n/cifar10n.npz
"""

import gzip
import sys
from pathlib import Path

import numpy as np
import torch


def load(src, name, shape):
    raw = gzip.open(Path(src) / name).read()
    n = int(np.prod(shape))
    return np.frombuffer(raw[len(raw) - 4 * n :], dtype=">f4").reshape(shape)


def images(src, name):
    planar = load(src, name, (10000, 3, 32, 32))
    return np.rint(planar * 255).astype(np.uint8).transpose(0, 2, 3, 1)


def main(src, human, out):
    x = np.concatenate([images(src, f"cifar10_train{i}_data.gz") for i in range(1, 6)])
    y = np.concatenate(
        [load(src, f"cifar10_train{i}_labels.gz", (10000,)) for i in range(1, 6)]
    ).astype(np.int64)
    xt = images(src, "cifar10_test_data.gz")
    yt = load(src, "cifar10_test_labels.gz", (10000,)).astype(np.int64)
    h = torch.load(human, weights_only=False)
    if not np.array_equal(h["clean_label"], y):
        raise SystemExit("CIFAR-10N clean labels do not match the mirror's training order")
    means = x.reshape(-1, 3).mean(0) / 255
    if not np.allclose(means, [0.4914, 0.4822, 0.4465], atol=2e-3):
        raise SystemExit(f"unexpected channel means {means}; pixel layout is wrong")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        x_train=x,
        y_train=y,
        x_test=xt,
        y_test=yt,
        **{k: np.asarray(v, dtype=np.int64) for k, v in h.items() if k != "clean_label"},
    )
    for k in ("aggre_label", "random_label1", "worse_label"):
        print(f"{k}: noise rate {1 - (h[k] == y).mean():.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
