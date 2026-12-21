# Experimental results

[Overview](../README.md) · [Main comparison](#main-comparison) · [Ablations](#cub-200-ablations) · [Additional datasets](#additional-datasets) · [Per-task CSV](taskwise.csv)

The [measurements](taskwise.csv) cover **138 runs** and **1,890 task evaluations**. Each row contains top-1 accuracy over all classes seen so far. `Proposed` identifies FC-PMC. Columns for class-order and training seeds identify matched runs. Task indices start at zero.

Run these commands from the repository root to check all task sequences and export a fresh summary.

```bash
python report.py
python report.py --csv summary.csv
```

**AA** is the arithmetic mean of a run's task accuracies, including task zero. **Final** is the last task accuracy. The tables report the mean ± sample standard deviation of these run-level metrics over three seeds. Bold entries mark the highest mean in each comparison. Differences are calculated before rounding.

## Main comparison

We evaluated eleven methods on each of the three selected datasets (99 runs). Schedules and training budgets vary by method.

### CUB-200

| Method | AA (%) | Final (%) |
|:--|--:|--:|
| L2P | 75.933 ± 0.860 | 67.203 ± 0.774 |
| DualPrompt | 79.812 ± 1.642 | 69.480 ± 2.266 |
| CODA-Prompt | 79.582 ± 4.205 | 69.053 ± 3.480 |
| APER+Adapter | 91.259 ± 1.209 | 86.853 ± 0.369 |
| SLCA | 89.113 ± 0.427 | 83.943 ± 0.427 |
| EASE | 85.906 ± 1.118 | 79.373 ± 0.134 |
| RanPAC | 92.897 ± 0.657 | 89.527 ± 0.304 |
| MOS | 93.251 ± 0.616 | 90.120 ± 0.069 |
| SSIAT | 92.743 ± 0.871 | 88.973 ± 0.669 |
| RSIAT | 92.971 ± 0.959 | 89.780 ± 0.747 |
| FC-PMC | **93.609 ± 0.475** | **90.783 ± 0.172** |

### OmniBenchmark

| Method | AA (%) | Final (%) |
|:--|--:|--:|
| L2P | 75.585 ± 1.166 | 65.210 ± 0.250 |
| DualPrompt | 76.178 ± 1.650 | 66.310 ± 1.166 |
| CODA-Prompt | 77.014 ± 1.339 | 66.923 ± 1.058 |
| APER+Adapter | 81.226 ± 0.634 | 73.817 ± 0.337 |
| SLCA | 82.083 ± 0.663 | 73.653 ± 0.465 |
| EASE | 76.104 ± 1.229 | 67.237 ± 0.270 |
| RanPAC | 86.291 ± 0.536 | 79.397 ± 0.479 |
| MOS | 86.346 ± 0.487 | 80.030 ± 0.425 |
| SSIAT | 84.972 ± 0.546 | 77.720 ± 0.275 |
| RSIAT | 86.727 ± 0.575 | 80.850 ± 0.280 |
| FC-PMC | **86.988 ± 0.598** | **81.047 ± 0.241** |

### ImageNet-A

| Method | AA (%) | Final (%) |
|:--|--:|--:|
| L2P | 53.260 ± 0.765 | 44.357 ± 0.829 |
| DualPrompt | 53.556 ± 2.492 | 41.730 ± 0.721 |
| CODA-Prompt | 57.183 ± 2.502 | 46.180 ± 1.489 |
| APER+Adapter | 67.431 ± 0.740 | 58.020 ± 1.558 |
| SLCA | 63.485 ± 2.927 | 50.510 ± 9.485 |
| EASE | 70.212 ± 1.154 | 60.223 ± 0.561 |
| RanPAC | 65.612 ± 0.975 | 57.623 ± 0.999 |
| MOS | 66.256 ± 2.352 | 57.647 ± 0.402 |
| SSIAT | 72.662 ± 1.354 | 63.667 ± 0.665 |
| RSIAT | 74.430 ± 1.081 | 66.577 ± 0.366 |
| FC-PMC | **74.572 ± 1.496** | **66.690 ± 0.717** |

## CUB-200 ablations

The seven variants account for 21 additional runs. All start from the corresponding RSIAT task-zero checkpoint. **Drop** is the full model minus the variant, in percentage points. Negative values indicate a higher mean for the variant.

| Method | Change | AA (%) | Final (%) | AA drop | Final drop |
|:--|:--|--:|--:|--:|--:|
| `proposed` | Full model | 93.609 ± 0.475 | 90.783 ± 0.172 | — | — |
| `identity` | Keep task transforms at identity | 93.598 ± 0.489 | 90.767 ± 0.134 | +0.011 | +0.017 |
| `no_consistency` | Remove feature consistency | 93.519 ± 0.418 | 90.500 ± 0.233 | +0.090 | +0.283 |
| `no_supcon` | Remove supervised contrastive loss | 93.652 ± 0.490 | 90.767 ± 0.275 | −0.043 | +0.017 |
| `no_prototype` | Skip prototype initialization | 93.613 ± 0.464 | 90.797 ± 0.362 | −0.005 | −0.013 |
| `last_epoch` | Use last epoch only | 93.614 ± 0.473 | 90.783 ± 0.200 | −0.005 | 0.000 |
| `unpaired` | Shuffle and augment both passes | 92.892 ± 0.723 | 89.033 ± 0.190 | +0.717 | +1.750 |
| `class_only` | Remove task-level loss during alignment | 93.579 ± 0.517 | 90.770 ± 0.178 | +0.030 | +0.013 |

The unpaired setting reduced Final by 1.40, 1.90 and 1.95 points in the three runs. These differences compare two FC-PMC settings. They do not isolate how much of the gain over RSIAT came from pairing alone.

## Additional datasets

We selected the three main benchmarks after observing positive mean differences on both metrics. Here are the other 18 runs. These use the same training seeds. VTAB has a fixed class order.

### CIFAR-100

| Method | AA (%) | Final (%) |
|:--|--:|--:|
| RSIAT | **94.961 ± 0.233** | **92.180 ± 0.020** |
| FC-PMC | 94.720 ± 0.284 | 91.537 ± 0.270 |

### ImageNet-R

| Method | AA (%) | Final (%) |
|:--|--:|--:|
| RSIAT | **87.181 ± 0.334** | **82.530 ± 0.541** |
| FC-PMC | 84.810 ± 0.539 | 76.550 ± 0.596 |

### VTAB

| Method | AA (%) | Final (%) |
|:--|--:|--:|
| RSIAT | **94.800 ± 0.085** | **94.780 ± 0.174** |
| FC-PMC | 94.434 ± 0.090 | 93.793 ± 0.123 |

## Scope of the comparison

- ImageNet-A test results informed development. The three paired differences in Final versus RSIAT were +0.60, −0.33 and +0.07 points.
- The OmniBenchmark partition contains 174 image hashes shared between training and test sets.
- CUB-200 uses a 9,430 / 2,358 incremental split. All ablation results come from this benchmark.
- Seen-class accuracy includes both new and earlier classes. Measuring forgetting separately requires additional metrics.

## Comparison implementations

This repository trains FC-PMC, its seven ablations and the matched [RSIAT](https://github.com/zjrzjrz/RSIAT/tree/9401303cb06b02a99c1a27773fb298674355ab7c) baseline. The per-task CSV also contains the runs from the following external implementations.

| Source | Experiment settings |
|:--|:--|
| [PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT/tree/7a6e904c5bc5cb7a4e1823b3434020be27469b63) | L2P, DualPrompt, CODA-Prompt, APER+Adapter, SLCA and EASE use the ImageNet-R configurations adapted to each task schedule, with batch size capped at 24. DualPrompt's pool covers all tasks. |
| [PILOT · RanPAC](https://github.com/LAMDA-CL/LAMDA-PILOT/tree/7a6e904c5bc5cb7a4e1823b3434020be27469b63) | Width 64, 20 initial epochs and 10,000 random projections. |
| [MOS](https://github.com/sun-hailong/AAAI25-MOS/tree/8d5e07c1535176ca2fa0c36881f6fd630418ccbc) | Width 16, 10 epochs per task and 30 alignment epochs. |
| [SSIAT](https://github.com/HAIV-Lab/SSIAT/tree/3f1f00d044785cb31c47b4c8eadea4314515fd33) | Width 64, 20 initial epochs, 10 incremental epochs and 5 alignment epochs. CUB-200 and OmniBenchmark use the ImageNet-R settings. ImageNet-A uses its own settings. |

For SLCA, if covariance factorization failed in single precision, we retried in double precision and regularized near-singular matrices when needed.
