"""Non-vacuous Flask demo smoke test.

[WHAT]
Exercises GET / and POST /api/predict with two deterministic, structurally
distinct 28x28 digit fixtures (vertical bar vs hollow ring), asserting the exact
JSON contract and that the Qutrit VQC does not emit a constant probability.

[WHY]
A smoke test that returns green with an unloaded pipeline or a collapsed circuit
is worse than no test. Missing checkpoint is an explicit skip (or a hard failure
with REQUIRE_MODEL=1), never a silent pass.
"""

import base64
import importlib.util
import io
import os
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def _fixture(kind: str) -> np.ndarray:
    img = np.zeros((28, 28), dtype=np.float32)
    if kind == "bar":
        img[4:24, 13:16] = 1.0
    else:
        img[5:23, 5:9] = 1.0
        img[5:23, 19:23] = 1.0
        img[5:9, 5:23] = 1.0
        img[19:23, 5:23] = 1.0
    return img


def _downsample_12(img: np.ndarray):
    small = Image.fromarray((img * 255).astype("uint8")).resize((3, 4), Image.Resampling.BILINEAR)
    return (np.array(small, dtype=np.float32) / 255.0).flatten().tolist()


def _png_data_url(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray((img * 255).astype("uint8")).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class AppSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("iris_api_app", ROOT / "src" / "api" / "app.py")
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load src/api/app.py module spec")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.client = module.app.test_client()

    def test_index_returns_200(self):
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_predict_is_non_vacuous_and_non_constant(self):
        checkpoint = ROOT / "models" / "latest" / "qutrit_vqc_weights.pt"
        if not checkpoint.exists():
            if os.environ.get("REQUIRE_MODEL") == "1":
                self.fail("models/latest/qutrit_vqc_weights.pt missing with REQUIRE_MODEL=1")
            self.skipTest("models/latest/ checkpoint not present; run ./run.sh first")

        responses = [
            self.client.post("/api/predict", json={"pixels": _downsample_12(_fixture(kind))})
            for kind in ("bar", "ring")
        ]
        probs = []
        for response in responses:
            self.assertEqual(response.status_code, 200, response.get_data(as_text=True)[:300])
            payload = response.get_json()
            self.assertEqual(payload.get("status"), "success")
            self.assertEqual(len(payload["trit_vector"]), 8)
            flat_shap = [value for row in payload["shap_attribution"] for value in row]
            self.assertEqual(len(flat_shap), 12)
            prob = float(payload["raw_prob"])
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)
            probs.append(prob)

        self.assertGreater(abs(probs[0] - probs[1]), 1e-3,
                           f"constant/collapsed output: bar={probs[0]} ring={probs[1]}")

    def test_real_held_out_digits_are_non_constant(self):
        """Undeniable proof: real MNIST 0/1 samples must not collapse to one class."""
        checkpoint = ROOT / "models" / "latest" / "qutrit_vqc_weights.pt"
        eval_path = ROOT / "models" / "latest" / "eval_data.pkl"
        if not checkpoint.exists() or not eval_path.exists():
            if os.environ.get("REQUIRE_MODEL") == "1":
                self.fail("models/latest/ checkpoint missing with REQUIRE_MODEL=1")
            self.skipTest("models/latest/ checkpoint not present; run ./run.sh first")
        data = joblib.load(eval_path)
        X, y = data["X_test_selected"], data["y_test"]
        results = []
        for label in (0, 1):
            for index in np.where(y == label)[0][:3]:
                response = self.client.post(
                    "/api/predict", json={"pixels": [float(v) for v in X[index]]}
                )
                self.assertEqual(response.status_code, 200)
                payload = response.get_json()
                self.assertEqual(len(payload["trit_vector"]), 8)
                results.append((int(label), int(payload["prediction"]),
                                float(payload["raw_prob"])))
        predictions = {item[1] for item in results}
        probabilities = [item[2] for item in results]
        self.assertGreater(len(predictions), 1,
                           f"collapsed to one class on real digits: {predictions}")
        self.assertGreater(float(np.std(probabilities)), 1e-3,
                           f"constant probabilities on real digits: {probabilities}")
        self.assertGreaterEqual(sum(p == y_true for y_true, p, _ in results), 4,
                                "fewer than 4/6 real held-out digits correct")

    def test_predict_image_full_28x28_pipeline(self):
        checkpoint = ROOT / "models" / "latest" / "qutrit_vqc_weights.pt"
        if not checkpoint.exists():
            self.skipTest("models/latest/ checkpoint not present; run ./run.sh first")
        response = self.client.post(
            "/predict_image", json={"image": _png_data_url(_fixture("bar"))}
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True)[:300])
        payload = response.get_json()
        self.assertEqual(len(payload["trit_vector"]), 8)
        self.assertIn("raw_prob", payload)

    def test_tasks_and_benchmarks_endpoints(self):
        tasks_resp = self.client.get("/api/tasks")
        self.assertEqual(tasks_resp.status_code, 200)
        tasks_payload = tasks_resp.get_json()
        self.assertEqual(tasks_payload.get("status"), "success")
        task_ids = {t["id"] for t in tasks_payload["tasks"]}
        self.assertTrue(
            {"mnist_binary", "mnist_multiclass", "fashion_multiclass"}.issubset(task_ids)
        )

        bench_resp = self.client.get("/api/benchmarks")
        self.assertEqual(bench_resp.status_code, 200)
        bench_payload = bench_resp.get_json()
        self.assertEqual(bench_payload.get("status"), "success")
        self.assertEqual(len(bench_payload["scaling_groups"]), 56)

    def test_multiclass_fashion_and_mnist_if_present(self):
        tasks_payload = self.client.get("/api/tasks").get_json()
        loaded = {t["id"] for t in tasks_payload["tasks"] if t["loaded"]}
        for task in ("mnist_multiclass", "fashion_multiclass"):
            if task not in loaded:
                continue
            resp = self.client.post(
                "/predict_image",
                json={"image": _png_data_url(_fixture("ring")), "task": task},
            )
            self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True)[:300])
            payload = resp.get_json()
            self.assertEqual(payload["num_classes"], 10)
            self.assertEqual(len(payload["class_probs"]), 10)
            self.assertEqual(payload["metrics"]["quantum_params"], 242)
            self.assertEqual(len(payload["trit_vector"]), 8)

    def test_evaluate_live_batch_and_kfold(self):
        checkpoint = ROOT / "models" / "latest" / "qutrit_vqc_weights.pt"
        if not checkpoint.exists():
            self.skipTest("models/latest/ checkpoint not present; run ./run.sh first")
        resp = self.client.post(
            "/api/evaluate_live",
            json={"task": "mnist_binary", "n_samples": 12, "k_folds": 3, "include_seed_folds": False},
        )
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True)[:300])
        payload = resp.get_json()
        self.assertEqual(payload.get("status"), "success")
        self.assertEqual(payload["n_evaluated"], 12)
        self.assertEqual(len(payload["confusion_matrix"]), 2)
        self.assertGreaterEqual(len(payload["batch_results"]), 1)
        self.assertGreaterEqual(len(payload["kfold_results"]), 1)


if __name__ == "__main__":
    unittest.main()
