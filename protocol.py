"""Fixed dataset schedules and one-factor ablations."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = {1: 1993, 2: 1994, 3: 1995}
DATASETS = ("cub", "omnibenchmark", "imageneta", "cifar224", "imagenetr", "vtab")
ABLATIONS = {
    "identity": {"identity_conditions": True},
    "no_consistency": {"condition_consistency_weight": 0.0},
    "no_supcon": {"contrastive_weight": 0.0},
    "no_prototype": {"prototype_init_tasks": "none"},
    "last_epoch": {"tail_average_epochs": 1},
    "unpaired": {"alignment_pairs": "shuffled_augmented"},
    "class_only": {"task_ca_weight": 0.0},
}


def config(name):
    if name not in (*DATASETS, "proposed"):
        raise ValueError(f"Unknown configuration: {name}")
    return json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf8"))


def training_config(dataset, seed, method, workers=8):
    if method not in ("baseline", "proposed", *ABLATIONS) or seed not in SEEDS:
        raise ValueError("Invalid method or seed")
    if method in ABLATIONS and dataset != "cub":
        raise ValueError("Ablations are defined on CUB-200 only")
    args = dict(config(dataset)["training"], seed=SEEDS[seed], train_seed=seed, workers=workers)
    if method != "baseline":
        args.update(config("proposed"), t0_auxiliary_epochs=args["init_epochs"])
    return args


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
