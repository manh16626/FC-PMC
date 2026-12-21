"""Recompute the comparison and ablation tables from per-task accuracies."""

import csv
import math
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

from protocol import ABLATIONS, DATASETS, ROOT, SEEDS, config

TABLE = ROOT / "results" / "taskwise.csv"
BASELINES = (
    "l2p",
    "dualprompt",
    "coda_prompt",
    "aper_adapter",
    "slca",
    "ease",
    "ranpac",
    "mos",
    "ssiat",
)
LABELS = dict(
    zip(
        BASELINES,
        (
            "L2P",
            "DualPrompt",
            "CODA-Prompt",
            "APER+Adapter",
            "SLCA",
            "EASE",
            "RanPAC",
            "MOS",
            "SSIAT",
        ),
    )
)
LABELS.update(Proposed="FC-PMC")
PAIRED = ("RSIAT", "Proposed")


def experiments():
    for ds in DATASETS[:3]:
        for name in (*BASELINES, *PAIRED):
            yield "comparison", ds, name
    for name in ABLATIONS:
        yield "ablation", "cub", name
    for ds in DATASETS[3:]:
        for name in PAIRED:
            yield "additional", ds, name


def read_curves(source=TABLE):
    """Require exactly one observation per task and seed in each experiment."""
    curves = defaultdict(dict)
    sizes = {ds: config(ds)["tasks"] for ds in DATASETS}
    expected = {(*key, seed) for key in experiments() for seed in SEEDS}
    with Path(source).open(encoding="utf-8", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream), 2):
            ds = row["dataset"]
            seed = int(row["train_seed"])
            key = row["group"], ds, row["method"], seed
            task = int(row["task"])
            score = float(row["top1"])
            if key not in expected or int(row["class_order_seed"]) != SEEDS[seed]:
                raise ValueError(f"Unexpected run or seed pair at row {i}")
            if not 0 <= task < sizes[ds] or task in curves[key]:
                raise ValueError(f"Invalid or duplicate task at row {i}")
            if not math.isfinite(score) or not 0 <= score <= 100:
                raise ValueError(f"Invalid top-1 percentage at row {i}")
            curves[key][task] = score
    for key in sorted(expected):
        if len(curves[key]) != sizes[key[1]]:
            raise ValueError(f"Incomplete task sequence for {key}")
    ordered = {key: tuple(row[t] for t in range(len(row))) for key, row in curves.items()}
    for (group, ds, name, seed), curve in ordered.items():
        if name == "Proposed" or group == "ablation":
            ref = "comparison" if group == "ablation" else group
            if curve[0] != ordered[ref, ds, "RSIAT", seed][0]:
                raise ValueError(f"Mismatched task-zero accuracy for {ds}/{name}/{seed}")
    return ordered


def summarize(curves):
    for key in experiments():
        runs = [curves[(*key, seed)] for seed in SEEDS]
        aa = [fmean(run) for run in runs]
        final = [run[-1] for run in runs]
        row = dict(zip(("group", "dataset", "method"), key))
        row.update(aa=fmean(aa), aa_sd=stdev(aa), final=fmean(final), final_sd=stdev(final))
        if key[0] == "ablation":
            full = [curves["comparison", "cub", "Proposed", seed] for seed in SEEDS]
            row["aa_drop_pp"] = fmean(fmean(r) - v for r, v in zip(full, aa))
            row["final_drop_pp"] = fmean(r[-1] - v for r, v in zip(full, final))
        yield row


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Write the summary to a new CSV file")
    args = parser.parse_args()
    curves = read_curves()
    rows = list(summarize(curves))
    print(f"{len(curves)} runs / {sum(map(len, curves.values()))} task evaluations")
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as stream:
            out = csv.DictWriter(stream, fieldnames=[*rows[0], "aa_drop_pp", "final_drop_pp"])
            out.writeheader()
            out.writerows(rows)
        return
    current = None
    for row in rows:
        pair = row["group"], row["dataset"]
        if current != pair:
            current = pair
            print(f"\n{pair[0]} / {pair[1]}     AA (%)             Final (%)")
        name = LABELS.get(row["method"], row["method"])
        print(
            f"{name:22} {row['aa']:7.3f} +/- {row['aa_sd']:.3f}    {row['final']:7.3f} +/- {row['final_sd']:.3f}"
        )


if __name__ == "__main__":
    main()
