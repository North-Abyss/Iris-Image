import base64
import csv
import glob
import io
import json
import os
import statistics
import sys
import time
import warnings
from collections import defaultdict
from typing import Any, Dict, List, Optional

# Ensure repository root and src directory are in sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from flask import Flask, jsonify, render_template, request
import joblib
import numpy as np
import torch
from PIL import Image

from classical.baselines import count_model_parameters, get_all_baselines
from data.loader import _extract_image_features
from quantum.qutrit_model import QutritClassifier
from quantum.qutrit_simple_cluster import QutritSimpleNet
from quantum.qutrit_cluster_net import UnifiedQutritNet
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

_API_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(
    __name__,
    template_folder=os.path.join(_API_DIR, "templates"),
    static_folder=os.path.join(_API_DIR, "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB max upload

FASHION_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
DIGIT_CLASSES = [f"Digit {i}" for i in range(10)]

TASK_SPECS: Dict[str, Dict[str, Any]] = {
    "mnist_binary": {
        "title": "Binary MNIST (0 vs 1)",
        "short_title": "Binary MNIST",
        "num_classes": 2,
        "feature_mode": "bilinear",
        "class_names": ["Digit 0", "Digit 1"],
    },
    "mnist_multiclass": {
        "title": "10-Class MNIST (0–9)",
        "short_title": "MNIST 10-Cls",
        "num_classes": 10,
        "feature_mode": "dct_12",
        "class_names": DIGIT_CLASSES,
    },
    "fashion_multiclass": {
        "title": "10-Class Fashion-MNIST",
        "short_title": "Fashion-MNIST",
        "num_classes": 10,
        "feature_mode": "dct_12",
        "class_names": FASHION_CLASSES,
    },
    "mnist_cluster": {
        "title": "10-Class MNIST — Lossless 2-Qutrit Clusters",
        "short_title": "MNIST Cluster",
        "num_classes": 10,
        "feature_mode": "cluster_patches",
        "class_names": DIGIT_CLASSES,
    },
    "fashion_cluster": {
        "title": "10-Class Fashion-MNIST — Lossless 2-Qutrit Clusters",
        "short_title": "Fashion Cluster",
        "num_classes": 10,
        "feature_mode": "cluster_patches",
        "class_names": FASHION_CLASSES,
    },
    "mnist_unified": {
        "title": "10-Class MNIST — Unified Qutrit Pipeline",
        "short_title": "MNIST Unified",
        "num_classes": 10,
        "feature_mode": "unified_patches",
        "class_names": DIGIT_CLASSES,
    },
    "fashion_unified": {
        "title": "10-Class Fashion-MNIST — Unified Qutrit Pipeline",
        "short_title": "Fashion Unified",
        "num_classes": 10,
        "feature_mode": "unified_patches",
        "class_names": FASHION_CLASSES,
    },
}

# Cache of loaded pipelines per task
TASK_PIPELINES: Dict[str, Dict[str, Any]] = {}

# Legacy globals kept for backward-compatible imports/tests (reflect mnist_binary)
preprocessor: Any = None
feature_selector: Any = None
quantum_model: Any = None
classical_baselines: Dict[str, Any] = {}
feature_names: List[str] = [f"pixel_{i}" for i in range(12)]
eval_samples: List[Dict[str, Any]] = []


def _find_task_model_dir(task: str) -> Optional[str]:
    """Locate the best local checkpoint directory for a given task."""
    if task == "mnist_binary":
        latest = os.path.join(REPO_ROOT, "models", "latest")
        if os.path.exists(os.path.join(latest, "preprocessor.pkl")):
            return latest
        root_models = os.path.join(REPO_ROOT, "models")
        if os.path.exists(os.path.join(root_models, "preprocessor.pkl")):
            return root_models
        return None

    if task in ("mnist_cluster", "fashion_cluster"):
        source_task = "mnist_multiclass" if task == "mnist_cluster" else "fashion_multiclass"
        cluster_dir = os.path.join(REPO_ROOT, "models", f"cluster_{source_task}")
        return cluster_dir if os.path.exists(os.path.join(cluster_dir, "cluster_weights.pt")) else None
    if task in ("mnist_unified", "fashion_unified"):
        source_task = "mnist_multiclass" if task == "mnist_unified" else "fashion_multiclass"
        unified_dir = os.path.join(REPO_ROOT, "models", f"unified_{source_task}")
        return unified_dir if os.path.exists(os.path.join(unified_dir, "unified_weights.pt")) else None
    for seed in (123, 42, 2027):
        pattern = os.path.join(
            REPO_ROOT,
            "models",
            "gh_benchmarks_v2_final",
            f"benchmark-{task}-radix_pack-seed{seed}",
            "models",
            "run_*",
        )
        for cand in sorted(glob.glob(pattern)):
            if os.path.exists(os.path.join(cand, "qutrit_vqc_weights.pt")):
                return cand
    return None


def _center_and_normalize_mnist_canvas(arr_28: np.ndarray) -> np.ndarray:
    """[WHAT] Crop, scale to 20px, and center a 28x28 digit by center-of-mass.

    [WHY] Raw user strokes often sit off-center or at the wrong scale; MNIST-style
    centering makes quick-drawn 4/7/8/9 distinguishable across all task models.
    Empty canvases return zeros unchanged instead of failing the bbox crop.
    """
    img = np.asarray(arr_28, dtype=np.float32)
    if img.ndim != 2 or img.shape != (28, 28) or img.max() <= 1e-6:
        return np.zeros((28, 28), dtype=np.float32)
    mask = img > 1e-6
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    crop = img[y0:y1 + 1, x0:x1 + 1]
    scale = 20.0 / max(crop.shape)
    new_w = max(1, int(round(crop.shape[1] * scale)))
    new_h = max(1, int(round(crop.shape[0] * scale)))
    zoom = np.array(
        Image.fromarray((np.clip(crop, 0, 1) * 255).astype("uint8")).resize(
            (new_w, new_h), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0
    mass = zoom.sum()
    if mass <= 1e-7:
        return np.zeros((28, 28), dtype=np.float32)
    yy, xx = np.mgrid[0:new_h, 0:new_w].astype(np.float32)
    cy, cx = float((yy * zoom).sum() / mass), float((xx * zoom).sum() / mass)
    out = np.zeros((28, 28), dtype=np.float32)
    oy = int(round(14 - cy))
    ox = int(round(14 - cx))
    sy0, sy1 = max(0, -oy), min(new_h, 28 - oy)
    sx0, sx1 = max(0, -ox), min(new_w, 28 - ox)
    if sy1 > sy0 and sx1 > sx0:
        out[oy + sy0:oy + sy1, ox + sx0:ox + sx1] = zoom[sy0:sy1, sx0:sx1]
    return out


def _build_eval_samples(task: str, eval_data: Dict[str, Any], spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Select representative held-out test samples for the given task."""
    X_test = eval_data.get("X_test_selected")
    y_test = eval_data.get("y_test")
    if X_test is None or y_test is None:
        return []

    samples: List[Dict[str, Any]] = []
    class_names = spec["class_names"]
    num_classes = spec["num_classes"]
    per_class_limit = 3 if num_classes == 2 else 1
    counts = {c: 0 for c in range(num_classes)}

    for i, raw_label in enumerate(y_test):
        label = int(raw_label)
        if label not in counts or counts[label] >= per_class_limit:
            continue
        counts[label] += 1
        cname = class_names[label] if label < len(class_names) else f"Class {label}"
        suffix = f" (Sample {counts[label]})" if per_class_limit > 1 else ""
        samples.append({
            "id": f"{task}_{label}_{counts[label]}",
            "label": label,
            "class_name": cname,
            "name": f"{cname}{suffix}",
            "pixels": [round(float(v), 4) for v in X_test[i]],
        })
        if all(v >= per_class_limit for v in counts.values()):
            break
    samples.sort(key=lambda sample: (sample["label"], sample["id"]))
    return samples


def load_task_pipeline(task: str, target_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Load and cache the Qutrit VQC, Preprocessor, baselines, and samples for a task."""
    if task in TASK_PIPELINES and target_dir is None:
        return TASK_PIPELINES[task]

    spec = TASK_SPECS.get(task)
    if spec is None:
        return None

    model_dir = target_dir or _find_task_model_dir(task)
    if not model_dir:
        return None
    is_cluster = task in ("mnist_cluster", "fashion_cluster")
    is_unified = task in ("mnist_unified", "fashion_unified")
    if not (is_cluster or is_unified) and not os.path.exists(os.path.join(model_dir, "preprocessor.pkl")):
        return None

    try:
        if is_unified:
            state = torch.load(os.path.join(model_dir, "unified_weights.pt"), map_location="cpu", weights_only=True)
            q_model = UnifiedQutritNet(num_classes=10)
            q_model.load_state_dict(state)
            q_model.eval()
            metrics_path = os.path.join(model_dir, "metrics_summary.json")
            metrics_summary = {}
            if os.path.exists(metrics_path):
                with open(metrics_path, "r") as handle:
                    payload = json.load(handle)
                    measures = [p for p in payload if p.get("seed") == 42] or (payload if isinstance(payload, dict) else [])
                    metrics_summary = {"accuracy": measures[0]["accuracy"] if measures else 0.0}
            eval_data = {}
            eval_path = os.path.join(model_dir, "eval_data.pkl")
            if os.path.exists(eval_path):
                eval_data = joblib.load(eval_path)
            bundle = {
                "task": task, "spec": spec, "model_dir": model_dir,
                "preprocessor": None, "feature_selector": None, "quantum_model": q_model,
                "classical_baselines": {}, "eval_samples": _build_eval_samples(task, eval_data, spec),
                "eval_data": eval_data, "metrics_summary": metrics_summary,
                "feature_mode": "unified_patches",
            }
            TASK_PIPELINES[task] = bundle
            print(f"✅ [{task}] Unified qutrit pipeline loaded (Params: {sum(p.numel() for p in q_model.parameters())})")
            return bundle
        if is_cluster:
            state = torch.load(os.path.join(model_dir, "cluster_weights.pt"), map_location="cpu", weights_only=True)
            state = {("head.weight" if k == "head_weight" else "head.bias" if k == "head_bias" else k): v
                     for k, v in state.items()}
            q_model = QutritSimpleNet(num_classes=10, n_layers=state["q_weights"].shape[0])
            q_model.load_state_dict(state)
            q_model.eval()
            metrics_path = os.path.join(model_dir, "metrics_summary.json")
            metrics_summary = {}
            if os.path.exists(metrics_path):
                with open(metrics_path, "r") as handle:
                    metrics_summary = json.load(handle)
            eval_data = {}
            eval_path = os.path.join(model_dir, "eval_data.pkl")
            if os.path.exists(eval_path):
                eval_data = joblib.load(eval_path)
            bundle = {
                "task": task, "spec": spec, "model_dir": model_dir,
                "preprocessor": None, "feature_selector": None, "quantum_model": q_model,
                "classical_baselines": {}, "eval_samples": _build_eval_samples(task, eval_data, spec),
                "eval_data": eval_data, "metrics_summary": metrics_summary,
                "feature_mode": "cluster_patches",
            }
            TASK_PIPELINES[task] = bundle
            print(f"✅ [{task}] Lossless cluster loaded (Params: {sum(p.numel() for p in q_model.parameters())})")
            return bundle

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prep = joblib.load(os.path.join(model_dir, "preprocessor.pkl"))
            fs_path = os.path.join(model_dir, "feature_selector.pkl")
            fs = joblib.load(fs_path) if os.path.exists(fs_path) else None

            eval_path = os.path.join(model_dir, "eval_data.pkl")
            eval_data = joblib.load(eval_path) if os.path.exists(eval_path) else {}

        weights_path = os.path.join(model_dir, "qutrit_vqc_weights.pt")
        if not os.path.exists(weights_path):
            return None

        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        n_layers = int(state_dict["q_weights"].shape[0])
        n_wires = int(state_dict["q_weights"].shape[1])
        num_classes = int(eval_data.get("num_classes", spec["num_classes"]))
        q_model = QutritClassifier(n_wires=n_wires, n_layers=n_layers, num_classes=num_classes)
        q_model.load_state_dict(state_dict)
        q_model.eval()

        baseline_files = {
            "Logistic Regression": "logistic_regression_baseline.pkl",
            "SVM (RBF)": "svm_rbf_baseline.pkl",
            "Random Forest": "random_forest_baseline.pkl",
            "XGBoost": "xgboost_baseline.pkl",
            "Classical MLP": "classical_mlp_64-32_baseline.pkl",
        }
        legacy_files = {
            "SVM (RBF)": "svm_(rbf)_baseline.pkl",
            "Classical MLP": "mlp_(neural_network)_baseline.pkl",
        }
        baselines: Dict[str, Any] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, fname in baseline_files.items():
                fpath = os.path.join(model_dir, fname)
                if not os.path.exists(fpath) and name in legacy_files:
                    fpath = os.path.join(model_dir, legacy_files[name])
                if os.path.exists(fpath):
                    try:
                        baselines[name] = joblib.load(fpath)
                    except Exception as exc:
                        reason = str(exc).splitlines()[0][:120]
                        print(f"ℹ️ Skipped baseline {name} for {task} (incompatible checkpoint: {reason})")

        metrics_path = os.path.join(model_dir, "metrics_summary.json")
        metrics_summary = {}
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as handle:
                metrics_summary = json.load(handle)

        samples = _build_eval_samples(task, eval_data, spec)
        bundle = {
            "task": task,
            "spec": spec,
            "model_dir": model_dir,
            "preprocessor": prep,
            "feature_selector": fs,
            "quantum_model": q_model,
            "classical_baselines": baselines,
            "eval_samples": samples,
            "eval_data": eval_data,
            "metrics_summary": metrics_summary,
            "feature_mode": eval_data.get("feature_mode", spec["feature_mode"]),
        }
        TASK_PIPELINES[task] = bundle
        print(
            f"✅ [{task}] Qutrit VQC loaded (Wires: {n_wires}, Layers: {n_layers}, "
            f"Classes: {num_classes}, Params: {sum(p.numel() for p in q_model.parameters())})"
        )
        return bundle
    except Exception as exc:
        print(f"⚠️ Failed to load pipeline for {task}: {exc}")
        return None


def load_pipeline(target_dir: Optional[str] = None):
    """Load default binary pipeline into legacy globals plus discover all local tasks."""
    global preprocessor, feature_selector, quantum_model, classical_baselines, eval_samples
    default_bundle = load_task_pipeline("mnist_binary", target_dir=target_dir)
    if default_bundle:
        preprocessor = default_bundle["preprocessor"]
        feature_selector = default_bundle["feature_selector"]
        quantum_model = default_bundle["quantum_model"]
        classical_baselines = default_bundle["classical_baselines"]
        eval_samples = default_bundle["eval_samples"]
        print(f"✅ Pipeline successfully loaded from {default_bundle['model_dir']}.")

    # Eagerly discover multi-class tasks if present
    for task_name in ("mnist_multiclass", "fashion_multiclass"):
        load_task_pipeline(task_name)


load_pipeline()


def _get_bundle(task: Optional[str]) -> Optional[Dict[str, Any]]:
    chosen = task or "mnist_binary"
    return load_task_pipeline(chosen)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/tasks", methods=["GET"])
def get_tasks():
    tasks = []
    for task_id, spec in TASK_SPECS.items():
        bundle = load_task_pipeline(task_id)
        loaded = bundle is not None
        q_params = (
            int(sum(p.numel() for p in bundle["quantum_model"].parameters()))
            if loaded
            else (72 if spec["num_classes"] == 2 else 242)
        )
        q_acc = None
        if loaded and bundle["metrics_summary"].get("qutrit_vqc"):
            q_acc = round(float(bundle["metrics_summary"]["qutrit_vqc"].get("Accuracy", 0.0)) * 100, 2)
        tasks.append({
            "id": task_id,
            "title": spec["title"],
            "short_title": spec["short_title"],
            "num_classes": spec["num_classes"],
            "feature_mode": bundle["feature_mode"] if loaded else spec["feature_mode"],
            "class_names": spec["class_names"],
            "quantum_params": q_params,
            "loaded": loaded,
            "sample_count": len(bundle["eval_samples"]) if loaded else 0,
            "checkpoint_accuracy_pct": q_acc,
        })
    return jsonify({"status": "success", "tasks": tasks})


@app.route("/api/samples", methods=["GET"])
def get_samples():
    task = request.args.get("task", "mnist_binary")
    bundle = _get_bundle(task)
    if bundle is None:
        return jsonify({"status": "success", "task": task, "samples": []})
    return jsonify({
        "status": "success",
        "task": task,
        "feature_mode": bundle["feature_mode"],
        "samples": bundle["eval_samples"],
    })


def _cluster_predict(arr_28: np.ndarray, task: str) -> Dict[str, Any]:
    """[WHAT] Predict with the lossless 2-qutrit cluster on a centered 28x28 digit."""
    bundle = _get_bundle(task)
    if bundle is None:
        raise RuntimeError(f"Task '{task}' is not loaded.")
    spec = bundle["spec"]
    started = time.time()
    img = np.asarray(arr_28, dtype=np.float32)
    if task.startswith("mnist"):
        img = _center_and_normalize_mnist_canvas(img)
    tensor = torch.from_numpy(img).float().div(255.0 if img.max() > 1.0 else 1.0).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(bundle["quantum_model"](tensor), dim=1).cpu().numpy()[0]
    pred = int(np.argmax(probs))
    return {
        "status": "success",
        "prediction": pred,
        "predicted_label": spec["class_names"][pred],
        "predicted_confidence": round(float(probs[pred]) * 100, 2),
        "num_classes": spec["num_classes"],
        "feature_mode": bundle["feature_mode"],
        "confidence_0": round(float(probs[0]) * 100, 2),
        "confidence_1": round(float(probs[1]) * 100, 2),
        "raw_prob": round(float(probs[pred]), 4),
        "class_probs": [
            {"class_id": i, "label": spec["class_names"][i], "prob": round(float(p) * 100, 2)}
            for i, p in enumerate(probs)
        ],
        "trit_vector": [int(v) for v in bundle["quantum_model"].patch_tensor(tensor)[0].flatten()[:8]],
        "downsampled_grid": [[round(float(v), 3) for v in row] for row in np.array(
            Image.fromarray((np.clip(img, 0, 1) * 255).astype("uint8")).resize((3, 4), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0],
        "binarized_grid": [[int(v > img.mean()) for v in row] for row in np.array(
            Image.fromarray((np.clip(img, 0, 1) * 255).astype("uint8")).resize((3, 4), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0],
        "latency_ms": round((time.time() - started) * 1000, 1),
        "metrics": {"wires_before": 81, "wires_after": 8 if bundle["feature_mode"] == "unified_patches" else 18,
                    "wire_reduction_pct": 90.1 if bundle["feature_mode"] == "unified_patches" else 77.8,
                    "quantum_params": int(sum(p.numel() for p in bundle["quantum_model"].parameters()))},
        "shap_attribution": [[0.0] * 3 for _ in range(4)],
        "classical_comparison": {},
    }


def _process_pixels_and_predict(flat_pixels: np.ndarray, task: str = "mnist_binary") -> Dict[str, Any]:
    """Run the 4-stage pipeline, classical comparison, and perturbation attribution."""
    bundle = _get_bundle(task)
    if bundle is None:
        raise RuntimeError(f"Task '{task}' is not loaded.")

    prep = bundle["preprocessor"]
    q_model = bundle["quantum_model"]
    baselines = bundle["classical_baselines"]
    spec = bundle["spec"]
    feature_mode = bundle["feature_mode"]
    num_classes = getattr(q_model, "num_classes", spec["num_classes"])
    class_names = spec["class_names"]

    start_time = time.time()

    X_raw = flat_pixels.reshape(1, 12).astype(np.float32)
    if feature_mode != "dct_12":
        X_raw = np.clip(X_raw, 0.0, 1.0)

    downsampled_grid = [[round(float(v), 3) for v in row] for row in X_raw.reshape(4, 3)]

    X_imp = prep.imputer.transform(X_raw)
    X_scl = prep.scaler.transform(X_imp)
    X_bin = (X_scl > prep.thresholds).astype(int)[0]
    binarized_grid = X_bin.reshape(4, 3).tolist()

    X_comp = prep.transform(X_raw)[0]
    trit_vector = [int(t) for t in X_comp]

    with torch.no_grad():
        x_tensor = torch.tensor(X_comp.reshape(1, -1), dtype=torch.float32)
        q_out = q_model(x_tensor).cpu().numpy()

    if num_classes == 2:
        q_prob = float(q_out.reshape(-1)[0])
        pred_class = 1 if q_prob >= 0.5 else 0
        conf_1 = q_prob
        conf_0 = 1.0 - q_prob
        probs_vec = [conf_0, conf_1]
        pred_prob = conf_1 if pred_class == 1 else conf_0
    else:
        probs_vec = [float(p) for p in q_out[0]]
        pred_class = int(np.argmax(probs_vec))
        pred_prob = float(probs_vec[pred_class])
        q_prob = pred_prob
        conf_0 = float(probs_vec[0])
        conf_1 = float(probs_vec[1]) if len(probs_vec) > 1 else pred_prob

    class_probs = [
        {
            "class_id": idx,
            "label": class_names[idx] if idx < len(class_names) else f"Class {idx}",
            "prob": round(float(p) * 100, 2),
        }
        for idx, p in enumerate(probs_vec)
    ]

    classical_res = {}
    for name, model in baselines.items():
        try:
            c_p = int(model.predict(X_raw)[0])
            c_label = class_names[c_p] if c_p < len(class_names) else f"Class {c_p}"
            if hasattr(model, "predict_proba"):
                proba_row = model.predict_proba(X_raw)[0]
                c_prob_pred = float(proba_row[c_p]) if c_p < len(proba_row) else 0.0
                c_prob_1 = float(proba_row[1]) if len(proba_row) > 1 else c_prob_pred
            else:
                c_prob_pred = 1.0
                c_prob_1 = 1.0 if c_p == 1 else 0.0
            classical_res[name] = {
                "prediction": c_p,
                "predicted_label": c_label,
                "confidence": round(c_prob_pred, 4),
                "confidence_1": round(c_prob_1, 4),
                "confidence_0": round(1.0 - c_prob_1, 4),
                "params": count_model_parameters(model),
            }
        except Exception as exc:
            classical_res[name] = {"error": str(exc)}

    perturbed = np.repeat(X_raw, 12, axis=0)
    baseline_val = prep.imputer.statistics_ if hasattr(prep.imputer, "statistics_") else np.zeros(12)
    for i in range(12):
        perturbed[i, i] = baseline_val[i]
    pert_comp = prep.transform(perturbed)
    with torch.no_grad():
        combined = torch.vstack([x_tensor, torch.tensor(pert_comp, dtype=torch.float32)])
        batch_out = q_model(combined).cpu().numpy()
        q_out = batch_out[:1]
        pert_out = batch_out[1:]
    if num_classes == 2:
        diffs = np.abs(q_prob - pert_out.reshape(-1))
    else:
        diffs = np.abs(pred_prob - pert_out[:, pred_class])
    shap_grid = [[round(float(diffs[r * 3 + c]), 4) for c in range(3)] for r in range(4)]

    quantum_params = int(sum(p.numel() for p in q_model.parameters()))
    mlp_params = (
        classical_res["Classical MLP"].get("params", 2945)
        if "Classical MLP" in classical_res
        else (2945 if num_classes == 2 else 3242)
    )
    elapsed_ms = round((time.time() - start_time) * 1000, 1)
    pred_label = class_names[pred_class] if pred_class < len(class_names) else f"Class {pred_class}"

    return {
        "status": "success",
        "task": task,
        "num_classes": num_classes,
        "feature_mode": feature_mode,
        "prediction": pred_class,
        "predicted_label": pred_label,
        "confidence_0": round(conf_0 * 100, 2),
        "confidence_1": round(conf_1 * 100, 2),
        "predicted_confidence": round(pred_prob * 100, 2),
        "class_probs": class_probs,
        "raw_prob": round(q_prob, 4),
        "downsampled_grid": downsampled_grid,
        "binarized_grid": binarized_grid,
        "trit_vector": trit_vector,
        "latency_ms": elapsed_ms,
        "metrics": {
            "wires_before": 12,
            "wires_after": 8,
            "wire_reduction_pct": 33.33,
            "quantum_params": quantum_params,
            "classical_mlp_params": mlp_params,
            "param_reduction_pct": round((1.0 - float(quantum_params) / max(1, mlp_params)) * 100, 2),
        },
        "classical_comparison": classical_res,
        "shap_attribution": shap_grid,
    }


@app.route("/predict_image", methods=["POST"])
def predict_image():
    """Receives base64 image data URL, extracts bilinear or dct_12 features, and classifies."""
    data = request.json or {}
    task = data.get("task", "mnist_binary")
    bundle = _get_bundle(task)
    if bundle is None:
        return jsonify({"error": f"Quantum model for task '{task}' not ready."}), 503

    try:
        image_data = data.get("image")
        if not image_data:
            return jsonify({"error": "No image data provided"}), 400
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        image_bytes = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(image_bytes)).convert("L")

        if bundle["feature_mode"] == "dct_12":
            img_28 = img.resize((28, 28), Image.Resampling.BILINEAR)
            arr_28 = np.array(img_28, dtype=np.float32)
            if task in ("mnist_binary", "mnist_multiclass"):
                arr_28 = _center_and_normalize_mnist_canvas(arr_28)
            feats, _ = _extract_image_features(
                torch.from_numpy(arr_28).unsqueeze(0), feature_mode="dct_12"
            )
            flat = feats[0]
        else:
            img_28 = img.resize((28, 28), Image.Resampling.BILINEAR)
            arr_28 = np.array(img_28, dtype=np.float32)
            if task in ("mnist_binary", "mnist_multiclass"):
                arr_28 = _center_and_normalize_mnist_canvas(arr_28)
            img_resized = Image.fromarray((np.clip(arr_28, 0, 1) * 255).astype("uint8")).resize(
                (3, 4), Image.Resampling.BILINEAR
            )
            flat = (np.array(img_resized, dtype=np.float32) / 255.0).flatten()

        if bundle["feature_mode"] in ("cluster_patches", "unified_patches"):
            return jsonify(_cluster_predict(arr_28, task))
        return jsonify(_process_pixels_and_predict(flat, task=task))
    except Exception as exc:
        import traceback
        return jsonify({"error": str(exc), "trace": traceback.format_exc()}), 500


@app.route("/predict_pixels", methods=["POST"])
def predict_pixels():
    """Directly predicts from a 12-element feature/pixel array."""
    data = request.json or {}
    task = data.get("task", "mnist_binary")
    if _get_bundle(task) is None:
        return jsonify({"error": f"Quantum model for task '{task}' not ready."}), 503

    try:
        pixels = data.get("pixels")
        if not pixels or len(pixels) != 12:
            return jsonify({"error": "Expected array of 12 pixel/feature floats"}), 400
        arr = np.array(pixels, dtype=np.float32)
        bundle = _get_bundle(task)
        if bundle["feature_mode"] in ("cluster_patches", "unified_patches"):
            if arr.size == 28 * 28:
                img_28 = np.clip(arr.reshape(28, 28), 0.0, 1.0)
            else:
                grid = np.clip(arr.reshape(4, 3), 0.0, 1.0)
                img_28 = np.array(
                    Image.fromarray((grid * 255).astype("uint8")).resize((28, 28), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
            return jsonify(_cluster_predict(img_28, task))
        return jsonify(_process_pixels_and_predict(arr, task=task))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/model_info", methods=["GET"])
def model_info():
    task = request.args.get("task", "mnist_binary")
    bundle = _get_bundle(task)
    if bundle is None:
        return jsonify({"error": f"Task '{task}' not loaded."}), 404

    q_model = bundle["quantum_model"]
    spec = bundle["spec"]
    q_params = int(sum(p.numel() for p in q_model.parameters()))
    if bundle["feature_mode"] in ("cluster_patches", "unified_patches"):
        unified = bundle["feature_mode"] == "unified_patches"
        q_metrics = bundle["metrics_summary"]
        acc = q_metrics.get("accuracy")
        return jsonify({
            "status": "success", "task": task, "title": spec["title"],
            "model_name": "Unified Qutrit Pipeline" if unified else "Lossless 2-Qutrit Patch Cluster",
            "framework": "PyTorch batched SU(3) + 4-qutrit coupling" if unified else "PyTorch batched 9x9 SU(3)",
            "feature_mode": bundle["feature_mode"], "num_classes": spec["num_classes"],
            "quantum_wires": 8 if unified else 18, "qudit_dimension": 3,
            "layers": q_model.local_cluster.n_layers if unified else q_model.n_layers,
            "trainable_parameters": q_params, "classical_mlp_parameters": 3242,
            "wire_reduction": "90.1% (81 pixels -> 8 qutrits)" if unified else "77.8% (81 pixels -> 18 qutrits)",
            "parameter_reduction": f"{round((1.0 - q_params / 3242) * 100, 2)}%",
            "test_accuracy": f"{acc * 100:.2f}%" if acc is not None else "N/A",
            "test_f1": "N/A",
        })
    mlp_params = (
        count_model_parameters(bundle["classical_baselines"]["Classical MLP"])
        if "Classical MLP" in bundle["classical_baselines"]
        else (2945 if spec["num_classes"] == 2 else 3242)
    )
    q_metrics = bundle["metrics_summary"].get("qutrit_vqc", {})
    acc = q_metrics.get("Accuracy")
    f1 = q_metrics.get("F1")

    return jsonify({
        "status": "success",
        "task": task,
        "title": spec["title"],
        "model_name": "Qutrit Variational Quantum Classifier (VQC)",
        "framework": "PennyLane default.qutrit",
        "feature_mode": bundle["feature_mode"],
        "num_classes": spec["num_classes"],
        "quantum_wires": q_model.n_wires,
        "qudit_dimension": 3,
        "layers": q_model.n_layers,
        "trainable_parameters": q_params,
        "classical_mlp_parameters": mlp_params,
        "wire_reduction": "33.33% (12 bits -> 8 trits)",
        "parameter_reduction": f"{round((1.0 - q_params / max(1, mlp_params)) * 100, 2)}%",
        "test_accuracy": f"{acc * 100:.2f}%" if acc is not None else "N/A",
        "test_f1": f"{f1 * 100:.2f}%" if f1 is not None else "N/A",
    })


@app.route("/api/benchmarks", methods=["GET"])
def get_benchmarks():
    """Return 3-seed v2 benchmark summaries and 56-group controlled scaling sweep."""
    scaling_rows = []
    csv_path = os.path.join(REPO_ROOT, "outputs", "ci_scaling_report", "scaling_results_merged.csv")
    if os.path.exists(csv_path):
        groups = defaultdict(list)
        with open(csv_path, newline="") as handle:
            for row in csv.DictReader(handle):
                key = (
                    row["factor"],
                    row["dataset"],
                    row["model"],
                    int(row["n_train"]),
                    int(row["epochs"]),
                )
                groups[key].append(row)
        for (factor, dataset, model, n_train, epochs), cells in sorted(groups.items()):
            accs = [float(r["Accuracy"]) * 100.0 for r in cells]
            f1s = [float(r["Macro-F1"]) * 100.0 for r in cells]
            times = [float(r["TrainTimeSec"]) for r in cells]
            scaling_rows.append({
                "factor": factor,
                "dataset": dataset,
                "model": model,
                "n_train": n_train,
                "epochs": epochs,
                "n_seeds": len(cells),
                "acc_mean": round(statistics.mean(accs), 2),
                "acc_std": round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0,
                "f1_mean": round(statistics.mean(f1s), 2),
                "f1_std": round(statistics.stdev(f1s), 2) if len(f1s) > 1 else 0.0,
                "time_mean": round(statistics.mean(times), 1),
            })

    v2_summary = []
    v2_root = os.path.join(REPO_ROOT, "models", "gh_benchmarks_v2_final")
    if os.path.isdir(v2_root):
        by_task_model = defaultdict(list)
        for path in sorted(glob.glob(os.path.join(v2_root, "benchmark-*-radix_pack-seed*", "models", "run_*", "metrics_summary.json"))):
            with open(path, "r") as handle:
                payload = json.load(handle)
            task_id = payload.get("task", "unknown")
            if payload.get("qutrit_vqc"):
                by_task_model[(task_id, "Qutrit VQC (d=3)")].append(payload["qutrit_vqc"])
            if payload.get("qubit_vqc"):
                by_task_model[(task_id, "Qubit VQC (d=2)")].append(payload["qubit_vqc"])
            for cname, cm in (payload.get("classical") or {}).items():
                by_task_model[(task_id, cname)].append(cm)

        for (task_id, model_name), entries in sorted(by_task_model.items()):
            accs = [float(e["Accuracy"]) * 100.0 for e in entries]
            f1s = [float(e.get("F1", e["Accuracy"])) * 100.0 for e in entries]
            params = [int(e.get("Params", 0)) for e in entries]
            v2_summary.append({
                "task": task_id,
                "model": model_name,
                "n_seeds": len(entries),
                "params": round(statistics.mean(params)),
                "acc_mean": round(statistics.mean(accs), 2),
                "acc_std": round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0,
                "f1_mean": round(statistics.mean(f1s), 2),
                "f1_std": round(statistics.stdev(f1s), 2) if len(f1s) > 1 else 0.0,
            })

    return jsonify({
        "status": "success",
        "v2_summary": v2_summary,
        "scaling_groups": scaling_rows,
    })


@app.route("/api/evaluate_live", methods=["POST"])
def evaluate_live():
    """Run live held-out batch evaluation + StratifiedKFold cross-validation."""
    data = request.get_json(silent=True) or {}
    task = data.get("task", "mnist_binary")
    n_samples = max(10, min(200, int(data.get("n_samples", 25))))
    k_folds = max(2, min(10, int(data.get("k_folds", 5))))
    include_seed_folds = bool(data.get("include_seed_folds", False))

    bundle = _get_bundle(task)
    if bundle is None:
        return jsonify({"error": f"Task '{task}' is not loaded."}), 404

    eval_data = bundle.get("eval_data") or {}
    X_all = eval_data.get("X_test_selected")
    y_all = eval_data.get("y_test")
    if X_all is None or y_all is None:
        return jsonify({"error": f"No held-out eval_data found for '{task}'."}), 404

    X_all = np.asarray(X_all, dtype=np.float32)
    y_all = np.asarray(y_all, dtype=np.int64)
    n_eval = min(n_samples, len(y_all))

    # Stratified subset for live evaluation
    rng = np.random.default_rng(42)
    classes = np.unique(y_all)
    chosen_idx = []
    per_cls = max(1, n_eval // len(classes))
    for c in classes:
        idx_c = np.where(y_all == c)[0]
        take = min(per_cls, len(idx_c))
        chosen_idx.extend(rng.choice(idx_c, size=take, replace=False).tolist())
    if len(chosen_idx) < n_eval:
        remaining = list(set(range(len(y_all))) - set(chosen_idx))
        need = min(n_eval - len(chosen_idx), len(remaining))
        chosen_idx.extend(rng.choice(remaining, size=need, replace=False).tolist())
    chosen_idx = sorted(chosen_idx[:n_eval])

    X_sub = X_all[chosen_idx]
    y_sub = y_all[chosen_idx]
    num_classes = bundle["spec"]["num_classes"]
    class_names = bundle["spec"]["class_names"]

    # 1. Live Qutrit VQC batch evaluation
    t0 = time.time()
    X_comp = bundle["preprocessor"].transform(X_sub)
    with torch.no_grad():
        q_out = bundle["quantum_model"](torch.tensor(X_comp, dtype=torch.float32)).cpu().numpy()
    if num_classes == 2:
        q_preds = (q_out.reshape(-1) >= 0.5).astype(np.int64)
    else:
        q_preds = np.argmax(q_out, axis=-1).astype(np.int64)
    q_time = round(time.time() - t0, 3)

    batch_results = [{
        "model": "Qutrit VQC (Ours)",
        "params": int(sum(p.numel() for p in bundle["quantum_model"].parameters())),
        "accuracy": round(float(accuracy_score(y_sub, q_preds)) * 100, 2),
        "macro_f1": round(float(f1_score(y_sub, q_preds, average="macro", zero_division=0)) * 100, 2),
        "time_sec": q_time,
    }]

    # 2. Live Classical Baselines on identical subset
    for name, clf in bundle["classical_baselines"].items():
        try:
            tc = time.time()
            c_preds = np.asarray(clf.predict(X_sub), dtype=np.int64)
            batch_results.append({
                "model": name,
                "params": count_model_parameters(clf),
                "accuracy": round(float(accuracy_score(y_sub, c_preds)) * 100, 2),
                "macro_f1": round(float(f1_score(y_sub, c_preds, average="macro", zero_division=0)) * 100, 2),
                "time_sec": round(time.time() - tc, 4),
            })
        except Exception as exc:
            batch_results.append({"model": name, "error": str(exc)})

    cm = confusion_matrix(y_sub, q_preds, labels=list(range(num_classes))).tolist()

    # 3. Live Stratified K-Fold Cross-Validation on classical models
    kfold_results = []
    min_class_count = int(min(np.bincount(y_all)))
    eff_k = min(k_folds, min_class_count)
    if eff_k >= 2:
        skf = StratifiedKFold(n_splits=eff_k, shuffle=True, random_state=42)
        fold_scores = defaultdict(lambda: {"acc": [], "f1": [], "time": 0.0})
        for tr_idx, te_idx in skf.split(X_all, y_all):
            X_tr_f, y_tr_f = X_all[tr_idx], y_all[tr_idx]
            X_te_f, y_te_f = X_all[te_idx], y_all[te_idx]
            for clf in get_all_baselines(random_state=42):
                if clf.name == "XGBoost":
                    continue  # keep k-fold snappy (<1.5s)
                t_f = time.time()
                clf.fit(X_tr_f, y_tr_f)
                preds_f = clf.predict(X_te_f)
                fold_scores[clf.name]["time"] += time.time() - t_f
                fold_scores[clf.name]["acc"].append(float(accuracy_score(y_te_f, preds_f)) * 100.0)
                fold_scores[clf.name]["f1"].append(
                    float(f1_score(y_te_f, preds_f, average="macro", zero_division=0)) * 100.0
                )
        for mname, sc in fold_scores.items():
            kfold_results.append({
                "model": mname,
                "k_folds": eff_k,
                "acc_mean": round(statistics.mean(sc["acc"]), 2),
                "acc_std": round(statistics.stdev(sc["acc"]), 2) if len(sc["acc"]) > 1 else 0.0,
                "f1_mean": round(statistics.mean(sc["f1"]), 2),
                "f1_std": round(statistics.stdev(sc["f1"]), 2) if len(sc["f1"]) > 1 else 0.0,
                "time_sec": round(sc["time"], 2),
            })

    # 4. Optional 3-Seed Quantum Fold Evaluation (seeds 42, 123, 2027)
    quantum_seed_folds = []
    if include_seed_folds:
        for seed in (42, 123, 2027):
            pattern = os.path.join(
                REPO_ROOT, "models", "gh_benchmarks_v2_final",
                f"benchmark-{task}-radix_pack-seed{seed}", "models", "run_*",
            )
            cands = sorted(glob.glob(pattern))
            if not cands:
                continue
            cdir = cands[0]
            w_path = os.path.join(cdir, "qutrit_vqc_weights.pt")
            p_path = os.path.join(cdir, "preprocessor.pkl")
            if not (os.path.exists(w_path) and os.path.exists(p_path)):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s_prep = joblib.load(p_path)
            s_sd = torch.load(w_path, map_location="cpu", weights_only=True)
            s_model = QutritClassifier(
                n_wires=int(s_sd["q_weights"].shape[1]),
                n_layers=int(s_sd["q_weights"].shape[0]),
                num_classes=num_classes,
            )
            s_model.load_state_dict(s_sd)
            s_model.eval()
            t_s = time.time()
            s_comp = s_prep.transform(X_sub)
            with torch.no_grad():
                s_out = s_model(torch.tensor(s_comp, dtype=torch.float32)).cpu().numpy()
            s_preds = (s_out.reshape(-1) >= 0.5).astype(np.int64) if num_classes == 2 else np.argmax(s_out, axis=-1)
            quantum_seed_folds.append({
                "seed": seed,
                "accuracy": round(float(accuracy_score(y_sub, s_preds)) * 100, 2),
                "macro_f1": round(float(f1_score(y_sub, s_preds, average="macro", zero_division=0)) * 100, 2),
                "time_sec": round(time.time() - t_s, 2),
            })

    return jsonify({
        "status": "success",
        "task": task,
        "n_evaluated": int(n_eval),
        "num_classes": num_classes,
        "class_names": class_names,
        "batch_results": batch_results,
        "confusion_matrix": cm,
        "kfold_results": kfold_results,
        "quantum_seed_folds": quantum_seed_folds,
    })


# Maintain backward compatibility
@app.route("/predict", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
def legacy_predict():
    """Backward-compatible JSON entry point: accepts 'pixels' or 'features' (12 floats)."""
    data = request.get_json(silent=True) or {}
    task = data.get("task", "mnist_binary")
    if _get_bundle(task) is None:
        return jsonify({"error": f"Quantum model for task '{task}' not ready."}), 503
    pixels = data.get("pixels") if data.get("pixels") is not None else data.get("features")
    if pixels is None or len(pixels) != 12:
        return jsonify({"error": "Expected 12 floats in 'pixels' or 'features', or use /predict_image"}), 400
    try:
        return jsonify(_process_pixels_and_predict(np.array(pixels, dtype=np.float32), task=task))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
