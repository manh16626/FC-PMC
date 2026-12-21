"""Exercise the actual learners on three small tasks without downloads."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from network.vision_transformer_adapter import Block
from protocol import ABLATIONS, training_config
from train import run
from utils.toolkit import AutoencoderSigmoid


class TinyViT(nn.Module):
    out_dim = 8

    def __init__(self, *args, **kwargs):
        super().__init__()
        cfg = SimpleNamespace(
            d_model=8,
            ffn_adapt=True,
            ffn_option="parallel",
            ffn_num=4,
            ffn_adapter_init_option="lora",
            ffn_adapter_scalar="0.1",
            ffn_adapter_layernorm_option="none",
        )
        self.blocks = nn.ModuleList(
            [Block(8, 2, mlp_ratio=2, config=cfg, layer_id=t) for t in range(2)]
        )
        self.norm = nn.LayerNorm(8)
        for name, p in self.named_parameters():
            p.requires_grad_(".adaptmlp." in name)

    def forward(self, x):
        x = x[:, None, :].repeat(1, 2, 1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 0]


class TinyData:
    content_sha256 = "fixture"
    nb_tasks = 3
    _class_order = np.random.RandomState(1993).permutation(15).tolist()

    def get_task_size(self, t):
        return 5

    def get_dataset(self, indices, source, mode):
        labels = torch.arange(15).repeat_interleave(4)
        gen = torch.Generator().manual_seed(31 if source == "train" else 17)
        images = torch.randn(60, 8, generator=gen) + torch.eye(15, 8)[labels]
        keep = torch.isin(labels, torch.as_tensor(indices))
        x, y = images[keep], labels[keep]
        return TensorDataset(torch.arange(len(y)), x, y)


def small_config(*args):
    cfg = training_config(*args)
    cfg.update(
        init_epochs=1,
        inc_epochs=5,
        ca_epochs=1,
        batch_size=20,
        init_cls=5,
        increment=5,
        ae_code_dims=4,
        condition_rank=2,
        workers=0,
    )
    return cfg


class TrainingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.enterContext(patch("builtins.print"))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        for name, mock in [
            ("utils.inc_net.get_convnet", TinyViT),
            ("models.rsiat.AutoencoderSigmoid", lambda **kw: AutoencoderSigmoid(8, 4)),
            ("train.training_config", small_config),
        ]:
            self.enterContext(patch(name, mock))

    def train(self, method, folder="", **kwargs):
        return run(
            TinyData(), "cub", method, 1, self.path / folder, 0, torch.device("cpu"), **kwargs
        )

    def test_all_variants_use_the_same_start(self):
        initial = self.train("baseline")
        for method in ("proposed", *ABLATIONS):
            with self.subTest(method=method):
                curve = self.train(method)
                self.assertEqual(curve["top1"][0], initial["top1"][0])
                self.assertEqual(len(curve["top1"]), 3)
                self.assertTrue(np.isfinite(curve["top1"]).all())

    def test_resume(self):
        for method in ("baseline", "proposed"):
            full = self.train(method, "continuous")
            self.train(method, "split", limit=2)
            with self.assertRaises(FileExistsError):
                self.train(method, "split")
            self.assertEqual(full, self.train(method, "split", resume=True))
            with self.assertRaises(FileExistsError):
                self.train(method, "split", resume=True)
