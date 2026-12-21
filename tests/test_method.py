"""Numerical checks for the training objectives and routing rule."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from data.data_manager import DataManager
from models.base import BaseLearner
from models.proposed import task_ca_loss
from network.conditional_adapter import LatentCondition, entropy_context
from protocol import digest, file_hash
from utils.loss import CosineMarginLoss
from utils.memory import bounded_displacement


class MethodTest(unittest.TestCase):
    def test_identity_initialization(self):
        x = torch.randn(2, 5, 64)
        module = LatentCondition(64, 8)
        self.assertTrue(torch.equal(x, module(x)))
        self.assertEqual(sum(p.numel() for p in module.parameters()), 1088)

    def test_routing_uses_minimum_normalized_entropy(self):
        scores = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
        self.assertEqual(entropy_context(scores, [2, 3], 20).tolist(), [1, 0])
        self.assertEqual(entropy_context(torch.zeros(1, 4), [2, 2], 20).item(), 0)

    def test_cosine_margin(self):
        logits = torch.tensor([[0.9, 0.1, 0.2], [0.5, 0.3, 0.4]], requires_grad=True)
        labels = torch.tensor([0, 2])
        actual = CosineMarginLoss(s=20, m=0.1)(logits, labels)
        expected = F.cross_entropy(20 * (logits - 0.1 * F.one_hot(labels, 3)), labels)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_task_alignment(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 2.0, 3.0, 1.0]])
        labels = torch.tensor([2, 0])
        loss, cls, task = task_ca_loss(logits, labels, 2)
        grouped = logits.softmax(1).view(2, 2, 2).sum(2)
        torch.testing.assert_close(task, F.nll_loss(grouped.log(), labels // 2))
        torch.testing.assert_close(cls, F.cross_entropy(logits, labels))
        torch.testing.assert_close(loss, task + cls)

    def test_streaming_displacement(self):
        rng = np.random.default_rng(13)
        old = rng.normal(size=(12, 8))
        new = rng.normal(size=(12, 8))
        centers = rng.normal(size=(5, 8))
        args = (None, old, new, centers, 4.0)
        np.testing.assert_array_equal(bounded_displacement(*args), BaseLearner.displacement(*args))

    def test_folder_protocol_and_image_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "tiny"
            checksum = hashlib.sha256()
            for split in ("train", "test"):
                for label in (0, 1):
                    path = base / split / str(label) / "sample.png"
                    path.parent.mkdir(parents=True)
                    Image.new("RGB", (8, 8), (label * 50, 30, 40)).save(path)
                    checksum.update(
                        digest([path.relative_to(base).as_posix(), label, file_hash(path)]).encode()
                    )
            record = {
                "training": {"dataset": "tiny", "increment": 1, "shuffle": True},
                "folder": "tiny",
                "classes": 2,
                "tasks": 2,
                "train_images": 2,
                "test_images": 2,
                "content_sha256": checksum.hexdigest(),
            }
            manager = DataManager(root, record, 1993)
            data = manager.get_dataset([1, 0], "train", "test")
            self.assertEqual(data.labels.tolist(), [1, 0])
            self.assertEqual(data[0][1].shape, (3, 224, 224))
            record["training"]["shuffle"] = False
            for seed in (1, 2, 3):
                self.assertEqual(DataManager(root, record, seed)._class_order, [0, 1])
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Split differs"):
                DataManager(root, record, 1993)
