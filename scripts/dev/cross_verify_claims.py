#!/usr/bin/env python3
"""Cross-verify every published scaling claim against the CI CSV and artifacts.

[WHAT]
Checks: (1) approved conclusion figures derived from
outputs/ci_scaling_report/scaling_results_merged.csv; (2) their presence in
docs/SCALING_AND_ABLATION.md, README.md, full-paper/main.tex and log.md;
(3) forbidden overclaim phrases absent; (4) config/scaling_anchor_v2.json
matches the local v2 artifacts when available; (5) demo checkpoint proof hashes
match models/latest/ files. Writes outputs/cross_verification.json.

[WHY]
A single command must be able to prove that prose, paper, anchor and demo all
agree with the measured CI data — no hand-transcribed numbers.
"""

import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "outputs/ci_scaling_report/scaling_results_merged.csv"
DOC = ROOT / "docs/SCALING_AND_ABLATION.md"
README = ROOT / "README.md"
PAPER = ROOT / "full-paper/main.tex"
LOG = ROOT / "log.md"
ANCHOR = ROOT / "config/scaling_anchor_v2.json"
PROOF = ROOT / "outputs/demo_checkpoint_proof.json"
OUT = ROOT / "outputs/cross_verification.json"


def load_groups():
    groups = defaultdict(list)
    with CSV.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["factor"], row["dataset"], row["model"],
                   int(row["n_train"]), int(row["epochs"]))
            groups[key].append(float(row["Accuracy"]) * 100.0)
    return {key: sum(values) / len(values) for key, values in groups.items()}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    groups = load_groups()

    def acc(factor, dataset, model, n, e):
        return groups[(factor, dataset, model, n, e)]

    fashion_q = lambda f, n, e: acc(f, "fashion_multiclass", "Qutrit VQC", n, e)
    fashion_b = lambda f, n, e: acc(f, "fashion_multiclass", "Qubit VQC", n, e)
    derived = {
        "gain_samples_pp": fashion_q("S", 2000, 25) - fashion_q("S", 250, 25),
        "gain_epochs_pp": fashion_q("E", 1000, 40) - fashion_q("E", 1000, 5),
        "qutrit_500": fashion_q("S", 500, 25),
        "qutrit_1000": fashion_q("S", 1000, 25),
        "qutrit_15ep": fashion_q("E", 1000, 15),
        "qutrit_25ep": fashion_q("E", 1000, 25),
        "qutrit_max": fashion_q("S", 2000, 25),
        "qubit_max": fashion_b("S", 2000, 25),
        "qubit_15ep": fashion_b("E", 1000, 15),
        "qubit_40ep": fashion_b("E", 1000, 40),
    }
    expected = {
        "gain_samples_pp": 11.60, "gain_epochs_pp": 8.40,
        "qutrit_500": 41.00, "qutrit_1000": 37.40,
        "qutrit_15ep": 41.80, "qutrit_25ep": 37.40,
        "qutrit_max": 44.40, "qubit_max": 54.53,
        "qubit_15ep": 53.20, "qubit_40ep": 52.93,
    }
    for key, want in expected.items():
        got = derived[key]
        check(f"CSV derives {key}={want:.2f}", abs(got - want) <= 0.005, f"got {got:.4f}")

    check("absolute ordering Qutrit < Qubit < classical",
          derived["qutrit_max"] < derived["qubit_max"] < 74.53,
          f"{derived['qutrit_max']:.2f} < {derived['qubit_max']:.2f} < 74.53")

    texts = {name: path.read_text() for name, path in
             (("docs", DOC), ("README", README), ("paper", PAPER), ("log", LOG))}
    figures = ["44.40", "54.53", "74.53", "76.60", "11.60", "8.40", "41.00", "37.40", "41.80", "53.20", "52.93"]
    for name in ("docs", "README", "paper", "log"):
        body = texts[name]
        # LaTeX escapes decimals as 44.40\%, README/docs as 44.40%.
        missing = [figure for figure in figures if figure not in body]
        check(f"{name} contains all approved figures", not missing, f"missing: {missing}")

    forbidden = ["without early plateauing", "confirming SU(3) circuits were optimization-starved",
                 "nearly doubled", "controlled scaling ablation"]
    # log.md is a historical audit trail (it records the old wording being fixed);
    # forbidden phrases are checked only in published claims.
    for phrase in forbidden:
        hits = [name for name, body in texts.items()
                if name != "log" and phrase.lower() in body.lower()]
        check(f"forbidden phrase absent: {phrase!r}", not hits, f"found in {hits}")

    for name in ("docs", "README", "paper"):
        body = texts[name].lower()
        check(f"{name} uses 'consistent with' and 'non-monotonic'",
              "consistent with" in body and "non-monotonic" in body or
              "nonmonotonic" in body or "non-monotonic" in body)

    # Anchor config vs local v2 artifacts (available on this laptop).
    anchors = json.loads(ANCHOR.read_text())
    mismatches = []
    for dataset, seeds in anchors.items():
        for seed, models in seeds.items():
            matches = list((ROOT / "models/gh_benchmarks_v2_final").glob(
                f"benchmark-{dataset}-radix_pack-seed{seed}/models/run_*/metrics_summary.json"))
            if not matches:
                continue
            payload = json.loads(matches[0].read_text())
            for model, entry in models.items():
                raw = (payload.get("qutrit_vqc" if model == "Qutrit VQC" else "qubit_vqc")
                       if model in ("Qutrit VQC", "Qubit VQC")
                       else payload.get("classical", {}).get(model))
                if not raw:
                    mismatches.append(f"{dataset}/{seed}/{model}: artifact missing")
                    continue
                for key in ("Accuracy", "F1", "Params"):
                    if abs(float(raw[key]) - float(entry[key])) > 1e-6:
                        mismatches.append(f"{dataset}/{seed}/{model}:{key}")
    check("anchor config matches v2 artifacts", not mismatches, "; ".join(mismatches[:8]))

    # Demo proof: fingerprint files must still match.
    if PROOF.exists():
        proof = json.loads(PROOF.read_text())
        check("demo proof source accuracy >= 0.5", float(proof["source_accuracy"]) >= 0.5,
              str(proof["source_accuracy"]))
        bad = [name for name, meta in proof["files"].items()
               if not (ROOT / proof["target"] / name).exists()
               or sha256(ROOT / proof["target"] / name) != meta["sha256"]]
        check("demo proof hashes match models/latest/", not bad, f"mismatched: {bad}")
    else:
        check("demo proof present", False, "outputs/demo_checkpoint_proof.json missing")

    failed = [item for item in checks if item["status"] == "FAIL"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"checks": checks, "failed": len(failed)}, indent=2) + "\n")
    print(f"{'PASS' if not failed else 'FAIL'}: {len(checks) - len(failed)}/{len(checks)} checks "
          f"(report: {OUT.relative_to(ROOT)})")
    for item in failed[:20]:
        print(" -", item["check"], item["detail"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
