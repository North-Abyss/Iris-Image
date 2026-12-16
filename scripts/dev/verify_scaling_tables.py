#!/usr/bin/env python3
"""Verify docs/SCALING_AND_ABLATION.md §6 tables against the merged CI CSV.

[WHAT]
Recomputes mean +/- std per (factor, dataset, model, n_train, epochs) from
outputs/ci_scaling_report/scaling_results_merged.csv and checks every matching
Accuracy / Macro-F1 cell in the §6 markdown tables within 0.02 percentage points.

[WHY]
Prevents hand-transcribed numbers from drifting away from the CI evidence.
Exits 1 on any missing, extra, or mismatched cell.
"""

import argparse
import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOLERANCE_PP = 0.02
CELL_RE = re.compile(r"(-?\d+\.\d+)(?:\s*±\s*(-?\d+\.\d+))?\s*%")


def expected_groups(csv_path: Path):
    groups = defaultdict(list)
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["factor"], row["dataset"], row["model"],
                   int(row["n_train"]), int(row["epochs"]))
            groups[key].append(row)
    result = {}
    for key, rows in groups.items():
        def stats(field):
            values = [float(r[field]) * 100.0 for r in rows]
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            return mean, std
        result[key] = (stats("Accuracy"), stats("Macro-F1"), len(rows))
    return result


def parse_cell(text: str):
    match = CELL_RE.search(text)
    if not match:
        raise ValueError(f"unparseable cell: {text!r}")
    return float(match.group(1)), float(match.group(2) or 0.0)


def doc_rows(doc_path: Path):
    text = doc_path.read_text()
    section = text.split("## 6.", 1)
    if len(section) != 2:
        raise ValueError("§6 section missing")
    rows = {}
    for line in section[1].splitlines():
        if not line.startswith("| "):
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) < 10 or parts[0] not in ("S", "E"):
            continue
        key = (parts[0], parts[1], parts[2], int(parts[3]), int(parts[4]))
        rows[key] = (parse_cell(parts[5]), parse_cell(parts[6]), parts)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(ROOT / "outputs/ci_scaling_report/scaling_results_merged.csv"))
    parser.add_argument("--doc", default=str(ROOT / "docs/SCALING_AND_ABLATION.md"))
    args = parser.parse_args()

    expected = expected_groups(Path(args.csv))
    actual = doc_rows(Path(args.doc))
    problems = []

    for key in sorted(set(expected) | set(actual)):
        if key not in actual:
            problems.append(f"MISSING in doc: {key}")
            continue
        if key not in expected:
            problems.append(f"EXTRA in doc: {key}")
            continue
        (acc_m, acc_s), (f1_m, f1_s), n = expected[key]
        (doc_acc_m, doc_acc_s), (doc_f1_m, doc_f1_s), _ = actual[key]
        for label, want, got in (
            ("Accuracy mean", acc_m, doc_acc_m),
            ("Accuracy std", acc_s, doc_acc_s),
            ("Macro-F1 mean", f1_m, doc_f1_m),
            ("Macro-F1 std", f1_s, doc_f1_s),
        ):
            if abs(want - got) > TOLERANCE_PP:
                problems.append(f"{key} {label}: CSV={want:.4f} doc={got:.4f}")
        seed_cell = actual[key][2][8]
        want_seeds = "1 (42)" if n == 1 else "3 (42,123,2027)"
        if seed_cell != want_seeds:
            problems.append(f"{key} Seeds: want {want_seeds!r} got {seed_cell!r}")

    if problems:
        print(f"FAIL: {len(problems)} discrepancy(ies)")
        for problem in problems[:40]:
            print(" -", problem)
        return 1
    print(f"PASS: {len(expected)} groups verified against {Path(args.csv).name} "
          f"(tolerance {TOLERANCE_PP} pp)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
