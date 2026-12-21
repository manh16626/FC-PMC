"""Task-boundary checkpoints for independent paper benchmark streams."""

import copy
import os
from pathlib import Path

import numpy as np
import torch

from utils.hashes import stats_hash, tensor_state_hash
from utils.memory import enable_recomputation
from utils.rng_state import capture_rng, restore_rng


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def save(path, model, curves, metadata):
    if model._known_classes != model._total_classes or any(
        len(v) != model._cur_task + 1 for v in curves.values()
    ):
        raise ValueError("Checkpoint only completed tasks and full metric curves")
    conditional = metadata["job"]["method"] != "baseline"
    if conditional:
        model.assert_backbone()
        if not model.auxiliary_calibrated:
            raise ValueError("Uncalibrated conditional checkpoint")
    payload = {
        "schema": "cil_v1",
        "stage": "task_complete",
        "metadata": copy.deepcopy(metadata),
        "task": model._cur_task,
        "known_classes": model._known_classes,
        "network": cpu_state(model._network),
        "flags": {k: p.requires_grad for k, p in model._network.named_parameters()},
        "modes": {k: m.training for k, m in model._network.named_modules()},
        "head_backup": {
            k: v.detach().cpu().clone() for k, v in model._network.fc.old_state_dict.items()
        },
        "class_means": model._class_means.copy(),
        "class_covs": model._class_covs.cpu().clone(),
        "old_ae": None if model.old_ae is None else cpu_state(model.old_ae),
        "ae_modes": None
        if model.old_ae is None
        else {k: m.training for k, m in model.old_ae.named_modules()},
        "radius": model.radius,
        "curves": copy.deepcopy(curves),
        "rng": capture_rng(),
        "conditional": None
        if not conditional
        else {
            "origin": model._reference,
            "frozen_hash": model._frozen_hash,
            "calibration_seconds": model._t0_calibration_seconds,
            "task_audits": model._task_audits,
            "prototype_initialized_task": model._prototype_initialized_task,
        },
    }
    # Store only tensors and primitive values for PyTorch's weights-only loader.
    payload["radius"] = float(payload["radius"])
    payload["class_means"] = torch.from_numpy(payload["class_means"])
    alg, keys, pos, has_gauss, cached = payload["rng"]["numpy"]
    payload["rng"]["numpy"] = (alg, torch.from_numpy(keys.astype(np.int64)), pos, has_gauss, cached)
    payload["network_hash"] = tensor_state_hash(payload["network"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pt.tmp")
    with temp.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def read(path, expected, manager, dim):
    p = torch.load(path, map_location="cpu", weights_only=True)
    p["class_means"] = p["class_means"].numpy()
    alg, keys, pos, has_gauss, cached = p["rng"]["numpy"]
    p["rng"]["numpy"] = (alg, keys.numpy().astype(np.uint32), pos, has_gauss, cached)
    if p.get("schema") != "cil_v1" or p.get("stage") != "task_complete":
        raise ValueError("Unsupported checkpoint")
    for key in ("job", "config_sha256", "data", "environment", "source_sha256"):
        if p["metadata"][key] != expected[key]:
            raise ValueError("Checkpoint provenance changed: " + key)
    if (
        "pretrained_backbone_sha256" in expected
        and p["metadata"]["pretrained_backbone_sha256"] != expected["pretrained_backbone_sha256"]
    ):
        raise ValueError("Checkpoint pretrained backbone differs")
    if (
        expected["job"]["method"] != "baseline"
        and "t0_sha256" in expected
        and p["metadata"]["t0_sha256"] != expected["t0_sha256"]
    ):
        raise ValueError("Task-zero checkpoint differs")
    if not 0 <= p["task"] < manager.nb_tasks:
        raise ValueError("Checkpoint task outside the task schedule")
    classes = sum(manager.get_task_size(t) for t in range(p["task"] + 1))
    if (
        p["known_classes"] != classes
        or p["class_means"].shape != (classes, dim)
        or tuple(p["class_covs"].shape) != (classes, dim, dim)
        or any(len(v) != p["task"] + 1 for v in p["curves"].values())
    ):
        raise ValueError("Incomplete task statistics/metrics")
    if not np.isfinite(p["class_means"]).all() or not torch.isfinite(p["class_covs"]).all():
        raise ValueError("Nonfinite class statistics")
    if any(not torch.isfinite(v).all() for v in p["network"].values()):
        raise ValueError("Nonfinite network tensors")
    if tensor_state_hash(p["network"]) != p["network_hash"]:
        raise ValueError("Checkpoint tensor hash differs")
    if (p["task"] == 0) != (p["old_ae"] is None):
        raise ValueError("Wrong projector stage")
    return p


def restore(model, manager, p):
    if model._cur_task != -1 or model._network.fc is not None:
        raise ValueError("Restore into an empty learner")
    for task in range(p["task"] + 1):
        model._network.update_fc(manager.get_task_size(task))
        if task == 0 and p["conditional"] is not None:
            model._network.install_conditioning(manager.get_task_size(0))
    model._network.load_state_dict(p["network"], strict=True)
    enable_recomputation(model._network)
    model._network.to(model._device)
    if set(p["flags"]) != set(dict(model._network.named_parameters())):
        raise ValueError("Parameter flags differ from reconstructed network")
    for k, parameter in model._network.named_parameters():
        parameter.requires_grad_(p["flags"][k])
    for k, module in model._network.named_modules():
        module.training = p["modes"][k]
    model._network.fc.old_state_dict = {k: v.to(model._device) for k, v in p["head_backup"].items()}
    model._cur_task = p["task"]
    model._known_classes = model._total_classes = p["known_classes"]
    model._class_means, model._class_covs = p["class_means"].copy(), p["class_covs"].clone()
    model.radius = p["radius"]
    model.data_manager = manager
    if p["old_ae"] is not None:
        model.old_ae = model._make_incremental_projector().to(model._device)
        model.old_ae.load_state_dict(p["old_ae"], strict=True)
        for k, module in model.old_ae.named_modules():
            module.training = p["ae_modes"][k]
    if p["conditional"] is not None:
        b = p["conditional"]
        model._reference, model._frozen_hash = b["origin"], b["frozen_hash"]
        model._t0_calibration_seconds, model._task_audits = (
            b["calibration_seconds"],
            b["task_audits"],
        )
        model.auxiliary_calibrated = True
        model._prototype_initialized_task = b["prototype_initialized_task"]
    model._network_module_ptr = model._network
    model.after_task()
    restore_rng(p["rng"])
    return copy.deepcopy(p["curves"])


def t0_import(model, p, t0_sha):

    if p["task"] != 0 or p["conditional"] is not None:
        raise ValueError("Matched freshly trained baseline T0 required")
    t0 = {
        "task": 0,
        "known_classes": p["known_classes"],
        "old_ae": None,
        "network": p["network"],
        "class_means": p["class_means"],
        "class_covs": p["class_covs"],
        "radius": p["radius"],
        "curve": {k: p["curves"][k] for k in ("top1", "top5")},
        "rng": p["rng"],
    }
    origin = {
        "t0_sha256": t0_sha,
        "t0_network_hash": p["network_hash"],
        "t0_statistics_hash": stats_hash(p["class_means"], p["class_covs"]),
        "t0_curve": t0["curve"],
        "feature_dim": model.feature_dim,
        "core_shapes": {k: list(v.shape) for k, v in p["network"].items()},
        "frozen_backbone_hash": tensor_state_hash(
            {
                k[8:]: v
                for k, v in p["network"].items()
                if k.startswith("convnet.") and ".adaptmlp." not in k
            }
        ),
    }
    import_t0(model, t0, origin)
    return copy.deepcopy(p["curves"])


def import_t0(model, t0, origin, restore_random=True):
    if (
        model._cur_task != -1
        or model._network.fc is not None
        or t0["task"] != 0
        or t0["old_ae"] is not None
    ):
        raise ValueError("Require a fresh learner and completed original T0")
    if (
        tensor_state_hash(t0["network"]) != origin["t0_network_hash"]
        or stats_hash(t0["class_means"], t0["class_covs"]) != origin["t0_statistics_hash"]
    ):
        raise ValueError("Original T0 tensors differ from the stored reference")
    if t0["curve"] != origin["t0_curve"] or not all(
        torch.isfinite(v).all() for v in t0["network"].values()
    ):
        raise ValueError("Invalid T0 curve or non-finite tensors")
    if not np.isfinite(t0["class_means"]).all() or not torch.isfinite(t0["class_covs"]).all():
        raise ValueError("Non-finite original T0 statistics")
    model._network.update_fc(t0["known_classes"])
    model._network.load_state_dict(t0["network"], strict=True)
    model._network.install_conditioning(t0["known_classes"])
    if tensor_state_hash(model._network.core_state()) != origin["t0_network_hash"]:
        raise ValueError("Original parameter subset was not imported bit-exactly")
    model._network.to(model._device)
    model._cur_task = 0
    model._known_classes = model._total_classes = t0["known_classes"]
    model._class_means, model._class_covs = t0["class_means"].copy(), t0["class_covs"].clone()
    model.radius = t0["radius"]
    model._reference = origin
    model._frozen_hash = origin["frozen_backbone_hash"]
    model.after_task()
    if restore_random:
        restore_rng(t0["rng"])
    return {k: list(v) for k, v in t0["curve"].items()}
