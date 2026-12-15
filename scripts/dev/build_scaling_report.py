#!/usr/bin/env python3
"""Merge scaling-sweep cell JSON artifacts into one markdown report and CSV.

Usage: python3 scripts/dev/build_scaling_report.py --cells <dir> --out <dir>
Standard library only. Reports mean +/- std only; no significance claims.
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

FIELDS = ["factor", "dataset", "model", "seed", "n_train", "epochs",
          "Accuracy", "Macro-F1", "TrainTimeSec", "Params", "anchor_reused"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", required=True)
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.cells).rglob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if payload.get("phase") != "sweep":
            continue
        rows.append({key: payload.get(key) for key in FIELDS})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scaling_results_merged.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    groups = defaultdict(list)
    for row in rows:
        key = (row["factor"], row["dataset"], row["model"], row["n_train"], row["epochs"])
        groups[key].append(row)

    lines = [
        "# Controlled Scaling Ablation — CI Results",
        "",
        "One variable at a time. `mean ± std` over available seeds; **no significance claims** with 3 seeds.",
        "C1 (Logistic Regression) budget is a solver-iteration count, not SGD epochs.",
        "Q1 (Qutrit VQC) is a single seed (42) reduced tier; all other rows use 3 seeds.",
        "",
    ]
    for key in sorted(groups):
        factor, dataset, model, n_train, epochs = key
        cells = groups[key]
        accs = [float(r["Accuracy"]) for r in cells]
        f1s = [float(r["Macro-F1"]) for r in cells]
        times = [float(r["TrainTimeSec"]) for r in cells]
        acc = f"{statistics.mean(accs):.4f} ± {statistics.stdev(accs):.4f}" if len(accs) > 1 else f"{accs[0]:.4f}"
        f1 = f"{statistics.mean(f1s):.4f} ± {statistics.stdev(f1s):.4f}" if len(f1s) > 1 else f"{f1s[0]:.4f}"
        t = f"{statistics.mean(times):.1f}s (n={len(times)})"
        anchors = sum(bool(r["anchor_reused"]) for r in cells)
        lines.append(
            f"| {factor} | {dataset} | {model} | {n_train} | {epochs} | {acc} | {f1} | {t} | {anchors}/{len(cells)} |"
        )
    header_at = 6
    lines.insert(header_at, "| Factor | Dataset | Model | N_train | Epochs | Accuracy | Macro-F1 | TrainTime | Anchor reused |")
    lines.insert(header_at + 1, "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    (out / "scaling_report.md").write_text("\n".join(lines) + "\n")
    print(f"merged {len(rows)} cells into {out / 'scaling_report.md'}")


if __name__ == "__main__":
    main()
