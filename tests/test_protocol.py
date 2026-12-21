"""Check the benchmark tables and dataset partitions without a GPU."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import prepare_split
from protocol import file_hash, training_config
from report import TABLE, read_curves, summarize


class ProtocolTest(unittest.TestCase):
    def test_benchmark_results(self):
        curves = read_curves()
        self.assertEqual(len(curves), 138)
        self.assertEqual(sum(map(len, curves.values())), 1890)
        rows = {(r["dataset"], r["method"]): r for r in summarize(curves)}
        self.assertEqual(len(rows), 46)
        for name, aa, final in [
            ("cub", 93.609, 90.783),
            ("omnibenchmark", 86.988, 81.047),
            ("imageneta", 74.572, 66.690),
        ]:
            row = rows[name, "Proposed"]
            self.assertAlmostEqual(row["aa"], aa, places=3)
            self.assertAlmostEqual(row["final"], final, places=3)
        self.assertAlmostEqual(rows["cub", "unpaired"]["final_drop_pp"], 1.75)
        self.assertAlmostEqual(rows["cub", "no_consistency"]["final_drop_pp"], 0.283, places=3)

    def test_corrupt_rows_are_rejected(self):
        rows = TABLE.read_text(encoding="utf8").splitlines()
        with TemporaryDirectory() as folder:
            filename = Path(folder) / "results.csv"
            for replacement in (
                [],
                [rows[1], rows[1]],
                [rows[1].rsplit(",", 1)[0] + ",nan"],
                [rows[1].replace("1993", "1995")],
            ):
                with self.subTest(replacement=replacement):
                    filename.write_text(
                        "\n".join([rows[0], *replacement, *rows[2:]]), encoding="utf8"
                    )
                    with self.assertRaises(ValueError):
                        read_curves(filename)

    def test_fixed_pairs(self):
        self.assertFalse(training_config("vtab", 1, "proposed")["shuffle"])
        self.assertTrue(training_config("cub", 1, "proposed")["shuffle"])
        for seed in (1, 2, 3):
            hp = training_config("cub", seed, "proposed")
            self.assertEqual((hp["train_seed"], hp["seed"]), (seed, 1992 + seed))
        with self.assertRaises(ValueError):
            training_config("imageneta", 1, "unpaired")

    def test_reference_manifests(self):
        for name, count in (("imageneta", 7500), ("imagenetr", 30000)):
            self.assertEqual(len(prepare_split.manifest(name)), count)

    def test_rebuild_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "one.jpg"
            img.write_bytes(b"sample")
            sha = file_hash(img)
            entries = [("train/n1/a.jpg", sha), ("test/n2/b.jpg", sha)]
            output = root / "split"
            with self.assertRaises(ValueError):
                prepare_split.materialize([("train/n1/c.jpg", "missing")], root, output)
            self.assertFalse(output.exists())
            prepare_split.materialize(entries, root, output)
            for name, expected in entries:
                self.assertEqual(file_hash(output / name), expected)
            with self.assertRaises(FileExistsError):
                prepare_split.materialize(entries, root, output)
