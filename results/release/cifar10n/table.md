### `aggre` labels (train noise 9.1%, n_seeds=2)

| Method | Test acc. (%) | Worst-class recall (%) | Mislabeled fit to wrong label (%) | Loss detects errors (AUROC) | Controller detects errors (AUROC) | Mean q noisy / clean | Fallback | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ce | 70.12 ± 1.27 | 48.4 ± 6.5 | 16.3 ± 0.9 | 0.869 ± 0.007 | – | – | – | 277 |
| gce | 70.16 ± 0.07 | 45.9 ± 6.9 | 15.8 ± 0.1 | 0.871 ± 0.003 | – | – | – | 259 |
| elr | 67.22 ± 0.56 | 16.4 ± 4.4 | 16.4 ± 0.1 | 0.858 ± 0.004 | – | – | – | 282 |
| adaptive | 70.23 ± 0.50 | 49.4 ± 7.1 | 15.3 ± 0.5 | 0.876 ± 0.003 | 0.824 ± 0.005 | 0.361 / 0.092 | 0.00 | 694 |
| full | 69.90 ± 0.31 | 48.8 ± 0.1 | 16.1 ± 0.4 | 0.873 ± 0.001 | 0.822 ± 0.008 | 0.382 / 0.101 | 0.00 | 713 |

### `worst` labels (train noise 40.2%, n_seeds=2)

| Method | Test acc. (%) | Worst-class recall (%) | Mislabeled fit to wrong label (%) | Loss detects errors (AUROC) | Controller detects errors (AUROC) | Mean q noisy / clean | Fallback | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ce | 66.27 ± 1.04 | 36.6 ± 1.4 | 12.9 ± 0.1 | 0.871 ± 0.000 | – | – | – | 288 |
| gce | 67.27 ± 0.22 | 39.4 ± 1.5 | 12.2 ± 0.5 | 0.889 ± 0.000 | – | – | – | 252 |
| elr | 52.88 ± 0.39 | 0.5 ± 0.6 | 17.5 ± 0.2 | 0.823 ± 0.001 | – | – | – | 243 |
| adaptive | 67.37 ± 0.30 | 47.2 ± 1.6 | 12.1 ± 0.1 | 0.896 ± 0.001 | 0.818 ± 0.004 | 0.305 / 0.072 | 0.00 | 631 |
| full | 65.98 ± 0.74 | 36.1 ± 7.2 | 12.5 ± 0.6 | 0.892 ± 0.009 | 0.816 ± 0.003 | 0.334 / 0.083 | 0.00 | 651 |
