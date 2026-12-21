"""Rebuild the ImageNet-A or ImageNet-R partition from locally extracted images."""

import argparse
import csv
import hashlib
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from protocol import ROOT, config, digest, file_hash


def manifest(dataset):
    record = config(dataset)
    with (ROOT / "splits" / f"{dataset}.csv").open(encoding="utf8", newline="") as stream:
        entries = [(row["relative"], row["sha256"]) for row in csv.DictReader(stream)]
    if any(
        not re.fullmatch(r"(train|test)/n[0-9]+/[A-Za-z0-9_-][A-Za-z0-9_.-]*", path)
        for path, _ in entries
    ):
        raise ValueError("Invalid image path")
    paths = {name for name, _ in entries}
    if len(paths) != record["train_images"] + record["test_images"] or len(paths) != len(entries):
        raise ValueError("Incomplete or duplicate image list")
    labels = {name: i for i, name in enumerate(sorted({p.split("/")[1] for p in paths}))}
    checksum = hashlib.sha256()
    for path, sha in entries:
        checksum.update(digest([path, labels[path.split("/")[1]], sha]).encode())
    if checksum.hexdigest() != record["content_sha256"]:
        raise ValueError("Image manifest differs from the reference split")
    return entries


def materialize(entries, source, destination):
    """Resolve files by content so names and source directory layout may differ."""
    if destination.exists():
        raise FileExistsError(f"Choose a fresh destination: {destination}")
    if not source.is_dir():
        raise FileNotFoundError(source)
    needed = {sha for _, sha in entries}
    found = {}
    for image in source.rglob("*"):
        if image.is_file() and image.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
            ".tif",
            ".tiff",
        }:
            sha = file_hash(image)
            if sha in needed:
                found[sha] = image
                if len(found) == len(needed):
                    break
    if missing := len(needed) - len(found):
        raise ValueError(f"Missing {missing} distinct image hashes. Check the source archive.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        tree = Path(tmp) / "images"
        for name, sha in entries:
            target = tree / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(found[sha], target)
            if file_hash(target) != sha:
                raise ValueError(f"Image changed during copy: {name}")
        tree.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("imageneta", "imagenetr"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    args = parser.parse_args()
    entries = manifest(args.dataset)
    destination = args.data_root / config(args.dataset)["folder"]
    materialize(entries, args.source, destination)
    print(f"Prepared {len(entries)} images in {destination}")


if __name__ == "__main__":
    main()
