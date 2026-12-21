"""Train one incremental stream or verify a published dataset split."""

import argparse
import itertools
import json
import logging
import random
import sys
from pathlib import Path

from protocol import (
    ABLATIONS,
    DATASETS,
    ROOT,
    SEEDS,
    config,
    digest,
    file_hash,
    training_config,
)

logger = logging.getLogger(__name__)


def evaluate(model, manager):
    import numpy as np

    pred, labels = model._eval_cnn(model.test_loader)
    hits = pred[:, 0] == labels
    bounds = np.cumsum([0] + [manager.get_task_size(i) for i in range(model._cur_task + 1)])
    by_task = [
        hits[(labels >= a) & (labels < b)].mean() * 100 for a, b in itertools.pairwise(bounds)
    ]
    return {
        "top1": float(np.round(hits.mean() * 100, 2)),
        "top5": float(np.round((pred == labels[:, None]).any(1).mean() * 100, 2)),
        "macro_task": float(np.mean(by_task)),
    }


def source_id():
    paths = [ROOT / "train.py", ROOT / "protocol.py"]
    for name in ("models", "data", "network", "utils"):
        paths.extend(sorted((ROOT / name).glob("*.py")))
    return digest({p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf8") for p in paths})


def run(manager, dataset, method, seed, output, workers, device, resume=False, limit=None):
    import numpy as np
    import timm
    import torch
    import torchvision

    from models.ablation import Ablated
    from models.baseline import Learner as Baseline
    from models.proposed import Learner as Proposed
    from utils.checkpoint import read, restore, save, t0_import
    from utils.hashes import tensor_state_hash
    from utils.memory import enable_recomputation

    root = Path(output) / dataset / f"seed{seed}"
    folder = root / method
    folder.mkdir(exist_ok=True, parents=True)
    latest = folder / "latest.pt"
    result = folder / "result.json"
    t0 = root / "baseline" / "task_00.pt"
    if result.exists():
        raise FileExistsError(f"Run already completed: {result}")
    if latest.exists() and not resume:
        raise FileExistsError(f"Pass --resume to continue {latest}")
    if method != "baseline" and not t0.exists():
        raise FileNotFoundError(
            f"Run --method baseline first for this dataset and seed. Missing {t0}"
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg = training_config(dataset, seed, method, workers)
    if cfg["shuffle"]:
        np.random.seed(SEEDS[seed])
        order = np.random.permutation(len(manager._class_order)).tolist()
    else:
        order = list(range(len(manager._class_order)))
    if order != manager._class_order:
        raise ValueError("Mismatched class order")
    runtime = dict(cfg, device=[device])
    if method == "baseline":
        model = Baseline(runtime)
    elif method == "proposed":
        model = Proposed(runtime)
    else:
        model = Ablated(runtime, method)
    backbone = tensor_state_hash(
        {k: v for k, v in model._network.convnet.state_dict().items() if ".adaptmlp." not in k}
    )

    def metadata(name):
        effective = dict(training_config(dataset, seed, name, workers), **ABLATIONS.get(name, {}))
        return {
            "job": {
                "method": name,
                "dataset": dataset,
                "train_seed": seed,
                "order_seed": SEEDS[seed],
            },
            "config": effective,
            "config_sha256": digest(effective),
            "source_sha256": source_id(),
            "data": {"content_sha256": manager.content_sha256, "class_order": order},
            "environment": {
                "python": list(sys.version_info[:2]),
                "torch": str(torch.__version__),
                "torchvision": str(torchvision.__version__),
                "numpy": np.__version__,
                "timm": timm.__version__,
                "device": device.type,
            },
            "pretrained_backbone_sha256": backbone,
        }

    meta = metadata(method)
    if method != "baseline":
        meta["t0_sha256"] = file_hash(t0)
    if latest.exists():
        p = read(latest, meta, manager, model.feature_dim)
        curves = restore(model, manager, p)
        meta = p["metadata"]
        del p
        if method == "baseline" and (not t0.exists() or file_hash(t0) != meta["t0_sha256"]):
            raise ValueError("The matched task-zero checkpoint changed")
    elif method == "baseline":
        curves = {"top1": [], "top5": [], "macro_task": []}
        enable_recomputation(model._network)
    else:
        p = read(t0, metadata("baseline"), manager, model.feature_dim)
        curves = t0_import(model, p, meta["t0_sha256"])
        del p
        enable_recomputation(model._network)
        model.calibrate_t0_auxiliary(manager)
        model._network.fc.backup()
        save(latest, model, curves, meta)

    stop = manager.nb_tasks if limit is None else min(manager.nb_tasks, limit)
    for task in range(model._cur_task + 1, stop):
        model.incremental_train(manager)
        scores = evaluate(model, manager)
        model.after_task()
        for key in curves:
            curves[key].append(scores[key])
        if task == 0:
            save(t0, model, curves, meta)
            meta["t0_sha256"] = file_hash(t0)
        save(latest, model, curves, meta)
        logger.info(
            "%s %s seed %d task %d/%d top-1 %.2f",
            method,
            dataset,
            seed,
            task + 1,
            manager.nb_tasks,
            scores["top1"],
        )
    if len(curves["top1"]) == manager.nb_tasks:
        summary = dict(
            meta, curves=curves, aa=float(np.mean(curves["top1"])), final=curves["top1"][-1]
        )
        tmp = result.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
        tmp.replace(result)
        print(f"AA {summary['aa']:.3f}   Final {summary['final']:.3f}   {result}")
    return curves


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--method", choices=("baseline", "proposed", *ABLATIONS), default="proposed")
    p.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        default=1,
        help="Training seed. The class order seed is paired automatically.",
    )
    p.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", action="store_true", help="Continue after the last complete task")
    p.add_argument(
        "--check-data",
        action="store_true",
        help="Verify the entire split and exit before loading a model",
    )
    p.add_argument(
        "--task-zero-only", action="store_true", help="Only create the shared baseline checkpoint"
    )
    a = p.parse_args()
    if a.method in ABLATIONS and a.dataset != "cub":
        p.error("Use --dataset cub for ablations")
    if a.task_zero_only and a.method != "baseline":
        p.error("--task-zero-only requires --method baseline")
    if a.workers < 0:
        p.error("--workers cannot be negative")
    import torch

    from data.data_manager import DataManager

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    record = config(a.dataset)
    print(f"Verifying {a.data_root / record['folder']}", flush=True)
    manager = DataManager(a.data_root, record, SEEDS[a.seed])
    print(f"Verified {a.dataset}: {manager.nb_tasks} tasks, {manager.content_sha256}", flush=True)
    if a.check_data:
        return
    if torch.cuda.device_count() != 1:
        p.error("Expose one CUDA device for training, e.g. CUDA_VISIBLE_DEVICES=0")
    run(
        manager,
        a.dataset,
        a.method,
        a.seed,
        a.output,
        a.workers,
        torch.device("cuda:0"),
        a.resume,
        1 if a.task_zero_only else None,
    )


if __name__ == "__main__":
    main()
