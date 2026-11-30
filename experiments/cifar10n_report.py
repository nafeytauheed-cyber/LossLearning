"""Collect CIFAR-10N run folders into results/release/cifar10n and a markdown table.

python experiments/cifar10n_report.py results/runs/cifar10n-A results/runs/cifar10n-B
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

ORDER = ["ce", "gce", "elr", "adaptive", "full"]
RELEASE = Path("results/release/cifar10n")


def fmt(mean, sd, scale=100, digits=2):
    if pd.isna(mean):
        return "–"
    sd = 0 if pd.isna(sd) else sd
    return f"{mean * scale:.{digits}f} ± {sd * scale:.{digits}f}"


def main(run_dirs):
    frames = []
    RELEASE.mkdir(parents=True, exist_ok=True)
    for run in map(Path, run_dirs):
        frames.append(pd.read_csv(run / "summary.csv"))
        for folder in run.iterdir():
            if folder.is_dir():
                target = RELEASE / folder.name
                shutil.rmtree(target, ignore_errors=True)
                shutil.copytree(folder, target)
        shutil.copy(run / "config.yaml", RELEASE / f"config-{run.name}.yaml")
    frame = pd.concat(frames).sort_values(["label_set", "method", "seed"])
    frame.to_csv(RELEASE / "summary.csv", index=False)
    g = frame.groupby(["label_set", "method"])
    agg = g[frame.select_dtypes("number").columns.drop("seed")].agg(["mean", "std"])
    seeds = g.seed.nunique()
    lines = []
    for label_set in frame.label_set.unique():
        noise = frame[frame.label_set == label_set].noise_rate.mean()
        lines += [
            f"### `{label_set}` labels (train noise {noise:.1%}, n_seeds={seeds[label_set].max()})",
            "",
            "| Method | Test acc. (%) | Worst-class recall (%) | Mislabeled fit to wrong label (%)"
            " | Loss detects errors (AUROC) | Controller detects errors (AUROC) | Mean q noisy / clean"
            " | Fallback | Time (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in [m for m in ORDER if (label_set, m) in agg.index]:
            r = agg.loc[(label_set, m)]
            q = (
                f"{r[('mean_q_noisy', 'mean')]:.3f} / {r[('mean_q_clean', 'mean')]:.3f}"
                if m in ("adaptive", "full")
                else "–"
            )
            ctrl = (
                fmt(
                    r[("controller_detect_auroc", "mean")],
                    r[("controller_detect_auroc", "std")],
                    1,
                    3,
                )
                if "controller_detect_auroc" in frame
                else "–"
            )
            fallback = (
                f"{r[('fallback_fraction', 'mean')]:.2f}" if m in ("adaptive", "full") else "–"
            )
            lines.append(
                f"| {m} | {fmt(r[('accuracy', 'mean')], r[('accuracy', 'std')])}"
                f" | {fmt(r[('worst_class_recall', 'mean')], r[('worst_class_recall', 'std')], 100, 1)}"
                f" | {fmt(r[('memorized_noisy', 'mean')], r[('memorized_noisy', 'std')], 100, 1)}"
                f" | {fmt(r[('loss_detect_auroc', 'mean')], r[('loss_detect_auroc', 'std')], 1, 3)}"
                f" | {ctrl} | {q}"
                f" | {fallback}"
                f" | {r[('runtime_seconds', 'mean')]:.0f} |"
            )
        lines.append("")
    table = "\n".join(lines)
    (RELEASE / "table.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main(sys.argv[1:])
