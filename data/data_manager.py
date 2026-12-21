"""Load the published splits without moving images or resampling classes."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR100, ImageFolder
from torchvision.datasets.folder import pil_loader

from protocol import digest, file_hash


class Samples(Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        sample = self.images[index]
        image = Image.fromarray(sample) if isinstance(sample, np.ndarray) else pil_loader(sample)
        return index, self.transform(image), self.labels[index]


class DataManager:
    def __init__(self, root, record, seed):
        cfg = record["training"]
        folder = Path(root) / record["folder"]
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing dataset directory: {folder}")
        self._increments = [cfg["increment"]] * record["tasks"]
        self.dataset_name = cfg["dataset"]
        self._train_trsf = transforms.Compose(
            [
                transforms.RandomResizedCrop(224, scale=(0.05, 1.0), ratio=(3.0 / 4.0, 4.0 / 3.0)),
                transforms.RandomHorizontalFlip(0.5),
                transforms.ToTensor(),
            ]
        )
        self._test_trsf = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ]
        )
        checksum = hashlib.sha256()
        if self.dataset_name == "cifar224":
            splits = [CIFAR100(str(root), train=train, download=False) for train in (True, False)]
            for path in sorted(folder.iterdir()):
                if path.is_file():
                    checksum.update(digest([path.name, None, file_hash(path)]).encode())
            self._train_data, self._test_data = (part.data for part in splits)
        else:
            splits = [ImageFolder(folder / s) for s in ("train", "test")]
            for part in splits:
                for name, label in part.samples:
                    path = Path(name)
                    checksum.update(
                        digest(
                            [path.relative_to(folder).as_posix(), label, file_hash(path)]
                        ).encode()
                    )
            self._train_data, self._test_data = (
                np.array([p for p, _ in part.samples]) for part in splits
            )
        if (
            splits[0].class_to_idx != splits[1].class_to_idx
            or len(splits[0].classes) != record["classes"]
        ):
            raise ValueError("Class mapping differs from the protocol")
        if [len(s) for s in splits] != [record["train_images"], record["test_images"]]:
            raise ValueError("Unexpected train/test counts")
        self.content_sha256 = checksum.hexdigest()
        if self.content_sha256 != record["content_sha256"]:
            raise ValueError(
                f"Split differs from the published run: {self.content_sha256}. Check image bytes, filenames and class folders."
            )
        self._class_order = (
            np.random.RandomState(seed).permutation(record["classes"]).tolist()
            if cfg["shuffle"]
            else list(range(record["classes"]))
        )
        inverse = np.argsort(self._class_order)
        self._train_targets, self._test_targets = (inverse[part.targets] for part in splits)

    @property
    def nb_tasks(self):
        return len(self._increments)

    def get_task_size(self, t):
        return self._increments[t]

    def get_dataset(self, indices, source, mode):
        x, y = {
            "train": (self._train_data, self._train_targets),
            "test": (self._test_data, self._test_targets),
        }[source]
        trsf = {"train": self._train_trsf, "test": self._test_trsf}[mode]
        # Preserve class-major ordering within each incremental task.
        take = np.concatenate([np.flatnonzero(y == i) for i in indices])
        return Samples(x[take], y[take], trsf)
