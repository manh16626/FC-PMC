<div align="center">

# FC-PMC

### Feature Consistency and Paired Class-Mean Correction<br>for Class-Incremental Adapter Tuning

**[Duc Manh Nguyen](https://github.com/manh16626)** · **Quynh-Trang Pham Thi**<br>
University of Engineering and Technology, Vietnam National University, Hanoi

[Installation](#installation) · [Datasets](#datasets) · [Training](#training-and-evaluation) · [Results](#results)

</div>

Official PyTorch implementation of **FC-PMC**. We use the same current-task images to preserve feature directions during adapter tuning and to correct stored class means after each update. Inference requires no task ID.

[![FC-PMC training, paired class-mean correction, classifier alignment and inference](assets/overview.png)](assets/overview.png)

## Installation

Use Python 3.11 or 3.12 on Linux or WSL. Training requires one visible NVIDIA GPU. The example uses PyTorch 2.8 with CUDA 12.8.

```bash
git clone https://github.com/manh16626/FC-PMC.git
cd FC-PMC
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Datasets

Use the [PILOT partitions](https://github.com/LAMDA-CL/LAMDA-PILOT#-datasets) below. Extract images to `datasets/<folder>/{train,test}/<class>/`. For CIFAR-100, extract the Python archive directly under `datasets/`.

| Download | Dataset ID | Folder | Tasks × classes |
|:--|:--|:--|--:|
| [CUB-200](https://drive.google.com/file/d/1XbUpnWpJPnItt5zQ6sHJnsjPncnNLvWb/view) | `cub` | `cub` | 20 × 10 |
| [OmniBenchmark](https://drive.google.com/file/d/1AbCP3zBMtv_TDXJypOCnOgX8hJmvJm3u/view) | `omnibenchmark` | `omnibenchmark` | 10 × 30 |
| [ImageNet-A](https://drive.google.com/file/d/19l52ua_vvTtttgVRziCZJjal0TPE9f2p/view) | `imageneta` | `imagenet-a` | 10 × 20 |
| [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | `cifar224` | `cifar-100-python` | 10 × 10 |
| [ImageNet-R](https://drive.google.com/file/d/1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR/view) | `imagenetr` | `imagenet-r` | 10 × 20 |
| [VTAB](https://drive.google.com/file/d/1xUiwlnx4k0oDhYi26KL5KwrCAya-mvJ_/view) | `vtab` | `vtab` | 5 × 10 |

CUB-200 uses the incremental split with 9,430 training and 2,358 test images. Run `python train.py --dataset cub --check-data` to verify it. For ImageNet-A or ImageNet-R in a different layout, see `python prepare_split.py --help`.

## Training and evaluation

[args.sh](args.sh) runs RSIAT and FC-PMC sequentially with a shared task-zero checkpoint. Each task ends with evaluation on all classes seen so far. The first run downloads the ImageNet-21K pretrained ViT-B/16 weights through `timm`.

```bash
export CUDA_VISIBLE_DEVICES=0
bash args.sh cub 1
```

| Experiment | Command |
|:--|:--|
| FC-PMC only, including task-zero setup | `bash args.sh cub 1 proposed` |
| RSIAT only | `bash args.sh cub 1 baseline` |
| Both methods on all six datasets and three seeds | `bash args.sh all all` |
| Seven CUB-200 ablations across three seeds | `bash args.sh cub all ablations` |

Use `bash args.sh --dry-run all all` to preview commands. Rerun the same training command after an interruption to skip finished runs and resume from the last completed task. Checkpoints and `result.json` are stored in `runs/<dataset>/seed<seed>/<method>/`.

## Results

Mean seen-class top-1 accuracy (%) over three runs. **AA** averages accuracy across tasks. **Final** is accuracy after the last task.

| Benchmark | RSIAT AA | RSIAT Final | FC-PMC AA | FC-PMC Final |
|:--|--:|--:|--:|--:|
| CUB-200 | 92.971 | 89.780 | **93.609** | **90.783** |
| OmniBenchmark | 86.727 | 80.850 | **86.988** | **81.047** |
| ImageNet-A | 74.430 | 66.577 | **74.572** | **66.690** |

We selected these benchmarks after evaluation. FC-PMC had lower final accuracy than RSIAT on CIFAR-100, ImageNet-R and VTAB.

Run `python report.py` without a GPU to recompute the [full tables and ablations](results/README.md) from the [per-task scores](results/taskwise.csv). The [task-by-task comparison](assets/task-gains.png) shows gains and losses against four baselines.

## Acknowledgments

Our implementation builds on [RSIAT](https://github.com/zjrzjrz/RSIAT/tree/9401303cb06b02a99c1a27773fb298674355ab7c) and draws on [FACET](https://arxiv.org/abs/2608.31096) for task-conditioned feature transformations. See [LICENSE](LICENSE) and [comparison implementations](results/README.md#comparison-implementations).

Eastern bluebird photograph by [N. Lewis, National Park Service](https://commons.wikimedia.org/wiki/File:Eastern_Bluebird_%28male%29_%2845635802031%29.jpg).
