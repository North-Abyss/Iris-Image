"""Phase 0 smoke-gate for the controlled scalability ablation runner.

[WHAT]
Runs src/scaling_ablation.py --phase smoke (1 epoch, 50 train/test samples,
--shap-samples 0 equivalent: SHAP is never invoked) and validates the per-cell
JSON contract for all four panel models.

[WHY]
Locks the four-model panel and its exact parameter counts before any expensive
Phase 1-3 sweep is authorised, so a broken harness cannot silently produce a
misleading scaling comparison.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = "/home/ksy/.venv/bin/python"
SCRIPT = ROOT / "src" / "scaling_ablation.py"

EXPECTED_PARAMS = {
    "Qutrit VQC": 242,
    "Qubit VQC": 242,
    "Logistic Regression": 130,
    "Classical MLP (64-32)": 3242,
}
REQUIRED_KEYS = {
    "Accuracy",
    "Macro-F1",
    "TrainTimeSec",
    "seed",
    "n_train",
    "epochs",
    "Params",
}


class ScalingSmokeGate(unittest.TestCase):
    def test_runner_compiles(self):
        result = subprocess.run(
            [sys.executable, "-m", "py_compile", str(SCRIPT)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"py_compile failed: {result.stderr}")

    def test_smoke_cells_contract(self):
        with tempfile.TemporaryDirectory(prefix="iris-scaling-smoke-") as out_dir:
            result = subprocess.run(
                [
                    PY,
                    str(SCRIPT),
                    "--phase",
                    "smoke",
                    "--out",
                    out_dir,
                    "--seed",
                    "42",
                    "--n-train",
                    "50",
                    "--epochs",
                    "1",
                    "--max-iter",
                    "1",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=900,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            cells = sorted(Path(out_dir).glob("*.json"))
            self.assertEqual(len(cells), 4, f"expected 4 cells, got {len(cells)}")

            by_model = {}
            for path in cells:
                payload = json.loads(path.read_text())
                for key in sorted(REQUIRED_KEYS):
                    self.assertIn(key, payload, f"{path.name} missing {key}")
                self.assertEqual(payload["epochs"], 1, path.name)
                self.assertEqual(payload["n_train"], 50, path.name)
                self.assertEqual(payload["seed"], 42, path.name)
                by_model[payload["model"]] = payload

            self.assertEqual(set(by_model), set(EXPECTED_PARAMS))
            for model, params in EXPECTED_PARAMS.items():
                self.assertEqual(by_model[model]["Params"], params, model)
                self.assertIsInstance(by_model[model]["Accuracy"], float, model)
                self.assertIsInstance(by_model[model]["Macro-F1"], float, model)
    def test_v2_anchor_reuse_contract(self):
        """The (1000, 25) anchor must come from existing v2 artifacts, never retrain."""
        code = (
            "import sys,json; sys.path.insert(0,'src'); "
            "from scaling_ablation import ALL_MODELS,load_anchor_metrics; "
            "print(json.dumps({m:load_anchor_metrics('fashion_multiclass',42,m) for m in ALL_MODELS}))"
        )
        result = subprocess.run([PY, "-c", code], cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        anchors = json.loads(result.stdout)
        for model, (metrics, path) in anchors.items():
            self.assertIsNotNone(path, f"no v2 anchor for {model}")
            for key in ("Accuracy", "F1", "TrainTimeSec", "Params"):
                self.assertIn(key, metrics, f"{model} anchor missing {key}")


if __name__ == "__main__":
    unittest.main()
