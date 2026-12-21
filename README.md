<div align="center">

# FC-PMC

### Feature Consistency and Paired Class-Mean Correction<br>for Class-Incremental Adapter Tuning

**[Duc Manh Nguyen](https://github.com/manh16626)** · **Quynh-Trang Pham Thi**<br>
University of Engineering and Technology, Vietnam National University, Hanoi

[![Python](https://img.shields.io/badge/Python-3.11%2B-356A91?style=flat-square)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-BC4D32?style=flat-square)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-24796E?style=flat-square)](LICENSE)

[Results](#results) · [Quick start](#quick-start) · [Datasets](#datasets) · [Training](#training) · [Ablations](#ablations) · [Full tables](results/README.md)

</div>

How can a classifier recognize earlier classes after its adapter changes, when the original images are no longer available? FC-PMC compares the old and new encoders on images from the **current task**. It stores class means and covariances for earlier classes.

[![FC-PMC overview showing feature consistency during training, paired mean correction, classifier alignment, and task-free inference](assets/overview.png)](assets/overview.png)

- **Feature consistency.** The student and frozen teacher process the same input under the same sampled earlier context. A squared distance between unit feature vectors penalizes changes in direction.
- **Paired class-mean correction.** Before and after training, both encoders process identical deterministic views and predict their own contexts. The difference between each pair estimates how nearby class means have shifted.
- **Prediction.** Gaussian feature samples update the classifier. At test time, each transformer block chooses a context by normalized entropy, without a task ID.

## Results

Mean seen-class top-1 accuracy (%) across three seed pairs. **AA** averages the accuracy measured after each task. **Final** is the accuracy after the last task. The last column gives the difference in Final versus the matched RSIAT runs, in percentage points.

| Benchmark | Tasks | RSIAT AA | RSIAT Final | FC-PMC AA | FC-PMC Final | Δ Final |
|:--|--:|--:|--:|--:|--:|--:|
| CUB-200 | 20 | 92.971 | 89.780 | **93.609** | **90.783** | +1.003 |
| OmniBenchmark | 10 | 86.727 | 80.850 | **86.988** | **81.047** | +0.197 |
| ImageNet-A | 10 | 74.430 | 66.577 | **74.572** | **66.690** | +0.113 |

We selected these three benchmarks after evaluation. Final accuracy was lower on CIFAR-100, ImageNet-R and VTAB. [All six datasets, ten baselines and sample standard deviations](results/README.md) are available alongside the [per-task measurements](results/taskwise.csv).

<details>
<summary><strong>Where do the gains occur?</strong> View the task-by-task comparison</summary>

![Differences in mean accuracy across tasks relative to RanPAC, MOS, SSIAT and RSIAT](assets/task-gains.png)

Each cell shows FC-PMC minus the row method in percentage points. Blue indicates a gain, orange a loss and gray a tie. Task indices start at zero.

</details>

## Quick start

Recompute the tables from 138 recorded runs with Python 3.11 or newer. This step uses only the standard library and works without a GPU.

```bash
git clone https://github.com/manh16626/FC-PMC.git
cd FC-PMC
python report.py
```

To train models, use a virtual environment with a CUDA build of PyTorch. The commands below target Linux or WSL with one visible NVIDIA GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use small synthetic tasks on CPU. Training loads ViT-B/16 weights pretrained on ImageNet-21K through `timm` on first use.

## Datasets

Download the corresponding partitions from [PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT#-datasets) or the links below. Place extracted images under `datasets/<folder>/{train,test}/<class>/`. For CIFAR-100, extract the Python archive directly under `datasets/`. Use `--data-root` to point to a different parent directory.

| Dataset | Argument | Folder | Train / test images | Tasks × classes |
|:--|:--|:--|--:|--:|
| [CUB-200](https://drive.google.com/file/d/1XbUpnWpJPnItt5zQ6sHJnsjPncnNLvWb/view) | `cub` | `cub` | 9,430 / 2,358 | 20 × 10 |
| [OmniBenchmark](https://drive.google.com/file/d/1AbCP3zBMtv_TDXJypOCnOgX8hJmvJm3u/view) | `omnibenchmark` | `omnibenchmark` | 89,697 / 5,985 | 10 × 30 |
| [ImageNet-A](https://drive.google.com/file/d/19l52ua_vvTtttgVRziCZJjal0TPE9f2p/view) | `imageneta` | `imagenet-a` | 6,000 / 1,500 | 10 × 20 |
| [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | `cifar224` | `cifar-100-python` | 50,000 / 10,000 | 10 × 10 |
| [ImageNet-R](https://drive.google.com/file/d/1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR/view) | `imagenetr` | `imagenet-r` | 24,000 / 6,000 | 10 × 20 |
| [VTAB](https://drive.google.com/file/d/1xUiwlnx4k0oDhYi26KL5KwrCAya-mvJ_/view) | `vtab` | `vtab` | 1,796 / 8,619 | 5 × 10 |

CUB-200 uses the incremental partition. Its counts differ from the standard CUB-200-2011 split. The loader checks file contents, relative names, class mappings and counts against the [experiment configurations](configs).

```bash
python train.py --dataset cub --check-data
```

For ImageNet-A and ImageNet-R, [split manifests](splits) also let you reconstruct the exact partition from a directory of locally extracted images. Run this only if the folder layout differs. The script matches files by SHA-256 and copies them into a fresh destination.

```bash
python prepare_split.py --dataset imageneta --source /path/to/extracted/imagenet-a
python train.py --dataset imageneta --check-data
```

## Training

Train RSIAT first. FC-PMC imports its matching task-zero weights and class statistics, then calibrates the auxiliary heads before the first incremental task.

```bash
export CUDA_VISIBLE_DEVICES=0
python train.py --dataset cub --method baseline --seed 1
python train.py --dataset cub --method proposed --seed 1
```

- To train only FC-PMC, append `--task-zero-only` to the baseline command, then run the proposed command.
- Repeat with `--seed 2` and `--seed 3`. The corresponding class-order seeds are 1993, 1994 and 1995 for training seeds 1, 2 and 3. VTAB uses its fixed class order.
- To continue an interrupted run, repeat its command with `--resume`. The last complete task is restored. An unfinished task starts again. The code checks the dataset, configuration, source and runtime before resuming.
- Each run writes `latest.pt` and, on completion, `result.json` under `runs/<dataset>/seed<seed>/<method>/`. Keep the matching `baseline/task_00.pt` available. Use `--output` for an independent experiment directory.

## Ablations

Run the seven CUB-200 variants after preparing the matching baseline checkpoint for each seed.

```bash
for seed in 1 2 3; do
  for method in identity no_consistency no_supcon no_prototype last_epoch unpaired class_only; do
    python train.py --dataset cub --method "$method" --seed "$seed"
  done
done
```

The largest change occurred when we shuffled the two passes independently and used random augmentations. Mean Final fell from 90.783% to 89.033%. This intervention changes both image pairing and augmentation. [See all seven ablations](results/README.md#cub-200-ablations).

## Implementation

| Component | Source |
|:--|:--|
| Training, evaluation and task-boundary recovery | [train.py](train.py) · [checkpoint.py](utils/checkpoint.py) |
| Context selection and adapter transforms | [conditional_adapter.py](network/conditional_adapter.py) |
| Feature consistency and contrastive objective | [consistency.py](models/consistency.py) |
| Paired passes and class-mean correction | [conditional.py](models/conditional.py) · [base.py](models/base.py) |
| Head initialization, averaging and classifier alignment | [proposed.py](models/proposed.py) |
| Ablation definitions | [protocol.py](protocol.py) · [ablation.py](models/ablation.py) |

## Acknowledgments

The implementation builds on [RSIAT](https://github.com/zjrzjrz/RSIAT/tree/9401303cb06b02a99c1a27773fb298674355ab7c) and uses task-conditioned feature transformations inspired by [FACET](https://arxiv.org/abs/2608.31096). See the [MIT license](LICENSE) for the original copyright notice. The [comparison notes](results/README.md#comparison-implementations) identify the other baseline repositories.

Eastern bluebird photograph in the overview by [N. Lewis, National Park Service](https://commons.wikimedia.org/wiki/File:Eastern_Bluebird_%28male%29_%2845635802031%29.jpg).
