#!/usr/bin/env python3
"""Install the best verified v2 binary Qutrit checkpoint into models/latest/.

[WHAT]
Selects the highest-accuracy `mnist_binary / radix_pack` checkpoint from the
local CI artifacts, copies weights + preprocessing artifacts into models/latest/
(all git-ignored), and writes a proof JSON with source path, accuracy and SHA-256.

[WHY]
A demo backed by an under-trained checkpoint predicts one class for every real
digit. This script makes the local demo reproducibly non-constant and auditable.

[USAGE]
Run inside the project's activated Python environment (e.g., .venv/bin/python;
it imports src/data/loader.py, which needs torch).
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.loader import DataBundle  # noqa: E402
from data.preprocessor import Preprocessor  # noqa: E402
FILES = ("qutrit_vqc_weights.pt", "preprocessor.pkl", "eval_data.pkl",
         "feature_names.pkl")
ARTIFACT_ROOT = ROOT / "models" / "gh_benchmarks_v2_final"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=str(ROOT / "models" / "latest"))
    args = parser.parse_args()

    candidates = []
    for metrics in ARTIFACT_ROOT.glob("benchmark-mnist_binary-radix_pack-seed*/models/run_*/metrics_summary.json"):
        payload = json.loads(metrics.read_text())
        quantum = payload.get("qutrit_vqc") or {}
        if "Accuracy" not in quantum:
            continue
        run_dir = metrics.parent
        if all((run_dir / name).exists() for name in FILES):
            candidates.append((float(quantum["Accuracy"]), int(payload.get("seed", 0)), run_dir))
    if not candidates:
        print("No complete v2 binary radix_pack checkpoint found. Run ./run.sh first.")
        return 1

    accuracy, seed, source = max(candidates, key=lambda item: (item[0], -item[1]))
    target = Path(args.target)
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(source / name, target / name)

    # CI artifacts were pickled with an older scikit-learn; refit the stateless
    # transformer locally on the exact training features so unpickling is clean.
    evaluation = joblib.load(target / "eval_data.pkl")
    bundle = DataBundle(
        X_train=evaluation["X_train_selected"],
        X_test=evaluation["X_test_selected"],
        y_train=evaluation.get("y_train", evaluation["y_test"]),
        y_test=evaluation["y_test"],
        feature_names=joblib.load(target / "feature_names.pkl"),
        dataset_name="mnist_binary",
        num_classes=int(evaluation.get("num_classes", 2)),
    )
    local_preprocessor = Preprocessor(encoding_mode="radix_pack", n_wires=8)
    local_preprocessor.fit_transform(bundle)
    joblib.dump(local_preprocessor, target / "preprocessor.pkl")

    proof = {
        "source_run": str(source.relative_to(ROOT)),
        "seed": seed,
        "task": "mnist_binary",
        "encoding": "radix_pack",
        "source_accuracy": accuracy,
        "num_classes": 2,
        "files": {name: {"sha256": sha256(target / name)} for name in FILES},
        "target": str(target.relative_to(ROOT)),
    }
    out = ROOT / "outputs" / "demo_checkpoint_proof.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(proof, indent=2) + "\n")
    print(f"Installed checkpoint: {proof['source_run']} (seed {seed}, accuracy {accuracy:.2%})")
    print(f"Proof: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
