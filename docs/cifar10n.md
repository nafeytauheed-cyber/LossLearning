# CIFAR-10N: real human label noise

The synthetic benchmarks flip labels at random. Real annotators make structured
mistakes (cat/dog, truck/automobile), which is the setting the contradiction
controller is meant for. This report runs LossLearning on
[CIFAR-10N](https://github.com/UCSC-REAL/cifar-10-100n) (Wei et al., ICLR 2022),
where each CIFAR-10 training image was relabeled by Amazon Mechanical Turk workers.

**Status: CPU pilot, 2 seeds, small CNN, 20 epochs.** These results describe this
budget only; they are not comparable to published CIFAR-10N numbers, which use
ResNet-34 trained for 100+ epochs on a GPU.

## Protocol

| Item | Choice |
|---|---|
| Label sets | `aggre` (majority vote, 9.1% wrong) and `worst` (any wrong worker label, 40.2% wrong) |
| Split | 50k training images split 90/10 into train/validation, stratified by the noisy label; seed-dependent, identical across methods |
| Validation | keeps the **noisy** labels; logged only, no model selection or early stopping |
| Test | the clean 10k CIFAR-10 test set, final epoch |
| Model | existing `cnn` encoder (≈39k parameters), 64-d embedding, random crop + flip |
| Optimizer | AdamW, lr 0.003, no schedule, batch 128, 20 epochs |
| Controller | warmup 5, ramp 5, bank 256, confidence 0.5, refresh every 2 epochs (the repo's image settings, not tuned) |
| Methods | CE, fixed GCE (q = 0.7), ELR (λ = 3, β = 0.7, paper defaults), adaptive (linear head), full (potential head) |
| Seeds | 1, 2 |

Clean training labels are never used in training. After training they are used
to measure how well each per-example signal ranks the real label errors:

- **loss detection**: final per-example cross-entropy on the observed label,
  the standard "small-loss" signal;
- **controller detection**: the controller's smoothed contradiction score.

Both are reported as AUROC and AUPRC (positive = mislabeled).

Data: images are verified to be in CIFAR-10N order (100% agreement with its
`clean_label` field). With `download: true` the runner uses torchvision; the
executed pilot used `scripts/prepare_cifar10n_owl.py` because the official
CIFAR-10 server was unreachable from the build machine.

## Results

### `aggre` labels (train noise 9.1%)

| Method | Test acc. (%) | Worst-class recall (%) | Mislabeled fit to wrong label (%) | Loss AUROC | Controller AUROC | Mean q, mislabeled / clean | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CE | 70.12 ± 1.27 | 48.4 ± 6.5 | 16.3 ± 0.9 | 0.869 ± 0.007 | – | – | 277 |
| GCE | 70.16 ± 0.07 | 45.9 ± 6.9 | 15.8 ± 0.1 | 0.871 ± 0.003 | – | – | 259 |
| ELR | 67.22 ± 0.56 | 16.4 ± 4.4 | 16.4 ± 0.1 | 0.858 ± 0.004 | – | – | 282 |
| Adaptive | **70.23 ± 0.50** | 49.4 ± 7.1 | 15.3 ± 0.5 | 0.876 ± 0.003 | 0.824 ± 0.005 | 0.361 / 0.092 | 694 |
| Full | 69.90 ± 0.31 | 48.8 ± 0.1 | 16.1 ± 0.4 | 0.873 ± 0.001 | 0.822 ± 0.008 | 0.382 / 0.101 | 713 |

### `worst` labels (train noise 40.2%)

| Method | Test acc. (%) | Worst-class recall (%) | Mislabeled fit to wrong label (%) | Loss AUROC | Controller AUROC | Mean q, mislabeled / clean | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CE | 66.27 ± 1.04 | 36.6 ± 1.4 | 12.9 ± 0.1 | 0.871 ± 0.000 | – | – | 288 |
| GCE | 67.27 ± 0.22 | 39.4 ± 1.5 | 12.2 ± 0.5 | 0.889 ± 0.000 | – | – | 252 |
| ELR | 52.88 ± 0.39 | 0.5 ± 0.6 | 17.5 ± 0.2 | 0.823 ± 0.001 | – | – | 243 |
| Adaptive | **67.37 ± 0.30** | **47.2 ± 1.6** | 12.1 ± 0.1 | 0.896 ± 0.001 | 0.818 ± 0.004 | 0.305 / 0.072 | 631 |
| Full | 65.98 ± 0.74 | 36.1 ± 7.2 | 12.5 ± 0.6 | 0.892 ± 0.009 | 0.816 ± 0.003 | 0.334 / 0.083 | 651 |

Mean ± SD over 2 seeds (SD of 2 values; training randomness only). Paired
accuracy differences from CE in percentage points (seed 1, seed 2):

| | aggre | worst |
|---|---|---|
| GCE | +0.88, −0.81 | +0.41, +1.57 |
| ELR | −2.41, −3.41 | −14.41, −12.39 |
| Adaptive | +0.65, −0.43 | +0.57, +1.62 |
| Full | +0.45, −0.90 | −1.55, +0.97 |

Per-run metrics, histories, split IDs, final losses, q and contradiction scores
are in [`results/release/cifar10n`](../results/release/cifar10n).

## What this shows

1. **The controller activates on real noise.** Unlike the Fashion-MNIST pilot,
   which ended in complete fallback, every adaptive run here has 0% fallback
   at the end, and every training example received a score. Mislabeled
   examples get roughly 4× the q of clean ones (0.36 vs 0.09 on `aggre`).

2. **But its contradiction score is a worse error detector than the loss.**
   Controller AUROC is 0.82 in all eight adaptive runs; the final per-example
   loss of the *same* models reaches 0.87–0.90, and even plain CE's loss reaches
   0.87. AUPRC shows the same gap (`worst`: 0.72–0.73 vs 0.85–0.86). Under this
   budget, the gradient-compatibility evidence adds no detection value beyond
   the small-loss signal it is meant to complement. Combining the two (mean of
   ranks) is also worse than the loss alone in all eight runs (e.g. `worst`,
   seed 1: 0.884 combined vs 0.895 loss), so at the final epoch the
   contradiction score is redundant with, and noisier than, the loss. This is
   the central question for the method and the main negative result so far.

3. **Accuracy gains are small and within seed noise.** Adaptive (linear head)
   has the best mean accuracy on both label sets, but its paired gains over CE
   (−0.4 to +1.6 points) overlap fixed GCE's (−0.8 to +1.6). The potential head
   does not help. The one notable signal is worst-class recall on `worst`
   labels (47.2% vs 36.6% CE and 39.4% GCE, consistent across both seeds),
   which is worth testing at full budget before drawing any conclusion.

4. **ELR is not a fair baseline in this setup.** With paper defaults (designed
   for ResNet-34, SGD and a learning-rate schedule), its training accuracy
   plateaus after about 5 epochs: the regularizer anchors the small, still
   underfit network to its early predictions. Its numbers here say nothing about
   ELR's merit; it needs its intended architecture and optimizer.

5. **The small network barely memorizes noise.** Only 12–17% of mislabeled
   training examples are fit to their wrong label, so the regime where robust
   losses matter most (a high-capacity network memorizing errors late in
   training) is largely absent. This limits every conclusion above.

## Next steps toward a paper-quality result

- Run `configs/cifar10n.yaml` on a GPU: `cnn_large` (or a ResNet), 100 epochs,
  3 seeds, `aggre`/`random1`/`worst`.
- Give ELR (and GCE) their published optimizer settings, add co-teaching or
  DivideMix, and tune every method's main hyperparameter on the **noisy**
  validation split by the same rule.
- Report detection AUROC over training time: the small-loss signal is known to
  degrade once memorization starts, which is exactly where a non-loss signal
  could add value.
- Repeat the loss + contradiction combination test at every epoch, not just the
  final one; a final-epoch null result does not rule out early-training value.
