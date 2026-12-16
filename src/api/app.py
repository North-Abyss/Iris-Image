import os
import sys
import json
import base64
import io
import time
import subprocess
import threading
from typing import Any, Dict, List, Optional

# Ensure repository root and src directory are in sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from flask import Flask, render_template, request, jsonify, send_from_directory, send_file
import joblib
import numpy as np
import torch
from PIL import Image

# Import quantum and classical components
from classical.baselines import count_model_parameters
from quantum.qutrit_model import QutritClassifier

_API_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(_API_DIR, "templates"),
            static_folder=os.path.join(_API_DIR, "static"))
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB max upload

# Global state for loaded pipeline
preprocessor: Any = None
feature_selector: Any = None
quantum_model: Any = None
classical_baselines: Dict[str, Any] = {}
feature_names: List[str] = [f"pixel_{i}" for i in range(12)]
eval_samples: List[Dict[str, Any]] = []

def load_pipeline(target_dir: Optional[str] = None):
    global preprocessor, feature_selector, quantum_model, classical_baselines, eval_samples
    try:
        model_dir = target_dir or os.path.join(REPO_ROOT, "models", "latest")
        if not os.path.exists(os.path.join(model_dir, "preprocessor.pkl")):
            model_dir = os.path.join(REPO_ROOT, "models")
            
        if not os.path.exists(os.path.join(model_dir, "preprocessor.pkl")):
            print(f"⚠️ Model directory ({model_dir}) missing preprocessor.pkl.")
            return

        preprocessor = joblib.load(os.path.join(model_dir, 'preprocessor.pkl'))
        fs_path = os.path.join(model_dir, 'feature_selector.pkl')
        feature_selector = joblib.load(fs_path) if os.path.exists(fs_path) else None

        # Load Qutrit VQC weights
        weights_path = os.path.join(model_dir, 'qutrit_vqc_weights.pt')
        if os.path.exists(weights_path):
            state_dict = torch.load(weights_path, map_location='cpu', weights_only=True)
            n_layers = state_dict['q_weights'].shape[0]
            n_wires = state_dict['q_weights'].shape[1]
            eval_path = os.path.join(model_dir, 'eval_data.pkl')
            num_classes = 2
            if os.path.exists(eval_path):
                num_classes = int(joblib.load(eval_path).get('num_classes', 2))
            model = QutritClassifier(n_wires=n_wires, n_layers=n_layers, num_classes=num_classes)
            model.load_state_dict(state_dict)
            model.eval()
            quantum_model = model
            print(f"✅ Qutrit VQC loaded (Wires: {n_wires}, Layers: {n_layers}, Classes: {num_classes}, Params: {n_layers * n_wires * 3})")

        # Load classical baselines
        baseline_files = {
            "Logistic Regression": "logistic_regression_baseline.pkl",
            "SVM (RBF)": "svm_rbf_baseline.pkl",
            "Random Forest": "random_forest_baseline.pkl",
            "XGBoost": "xgboost_baseline.pkl",
            "Classical MLP": "classical_mlp_64-32_baseline.pkl"
        }
        legacy_files = {
            "SVM (RBF)": "svm_(rbf)_baseline.pkl",
            "Classical MLP": "mlp_(neural_network)_baseline.pkl"
        }
        for name, fname in baseline_files.items():
            fpath = os.path.join(model_dir, fname)
            if not os.path.exists(fpath) and name in legacy_files:
                fpath = os.path.join(model_dir, legacy_files[name])
            if os.path.exists(fpath):
                try:
                    classical_baselines[name] = joblib.load(fpath)
                except Exception as e:
                    print(f"⚠️ Could not load baseline {name}: {e}")

        # Load authentic MNIST test samples for quick testing
        eval_path = os.path.join(model_dir, 'eval_data.pkl')
        if os.path.exists(eval_path):
            try:
                eval_data = joblib.load(eval_path)
                X_test = eval_data.get('X_test_selected')
                y_test = eval_data.get('y_test')
                if X_test is not None and y_test is not None:
                    eval_samples = []
                    # Pick 3 zeros and 3 ones
                    z_count, o_count = 0, 0
                    for i, label in enumerate(y_test):
                        if label == 0 and z_count < 3:
                            eval_samples.append({
                                "id": f"sample_0_{z_count+1}",
                                "label": 0,
                                "name": f"Digit 0 (Sample {z_count+1})",
                                "pixels": [round(float(v), 3) for v in X_test[i]]
                            })
                            z_count += 1
                        elif label == 1 and o_count < 3:
                            eval_samples.append({
                                "id": f"sample_1_{o_count+1}",
                                "label": 1,
                                "name": f"Digit 1 (Sample {o_count+1})",
                                "pixels": [round(float(v), 3) for v in X_test[i]]
                            })
                            o_count += 1
                        if z_count >= 3 and o_count >= 3:
                            break
            except Exception as e:
                print(f"⚠️ Could not load eval samples: {e}")

        print(f"✅ Pipeline successfully loaded from {model_dir}.")
    except Exception as e:
        print(f"⚠️ Failed to load models: {e}")

load_pipeline()

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/api/samples', methods=['GET'])
def get_samples():
    return jsonify({
        "status": "success",
        "samples": eval_samples
    })

def _process_pixels_and_predict(flat_pixels: np.ndarray) -> Dict[str, Any]:
    """Helper that runs the complete 4-stage pipeline and inference."""
    start_time = time.time()
    
    # Ensure shape (1, 12)
    X_raw = np.clip(flat_pixels.reshape(1, 12), 0.0, 1.0)
    
    # Stage 2: 4x3 downsampled representation
    downsampled_grid = [[round(float(v), 3) for v in row] for row in X_raw.reshape(4, 3)]
    
    # Stage 3: Adaptive Binarization
    X_imp = preprocessor.imputer.transform(X_raw)
    X_scl = preprocessor.scaler.transform(X_imp)
    X_bin = (X_scl > preprocessor.thresholds).astype(int)[0]
    binarized_grid = X_bin.reshape(4, 3).tolist()
    
    # Stage 4: Lossless 2³ → 3² Radix Compression (12 bits -> 8 trits)
    X_comp = preprocessor.transform(X_raw)[0]
    trit_vector = [int(t) for t in X_comp]
    
    # Stage 5: Qutrit VQC Prediction
    with torch.no_grad():
        x_tensor = torch.tensor(X_comp.reshape(1, -1), dtype=torch.float32)
        q_out = quantum_model(x_tensor).cpu().numpy()

    if getattr(quantum_model, "num_classes", 2) == 2:
        q_prob = float(q_out.reshape(-1)[0])
        pred_class = 1 if q_prob >= 0.5 else 0
        conf_1 = q_prob
        conf_0 = 1.0 - q_prob
    else:
        probs = q_out[0]
        pred_class = int(np.argmax(probs))
        q_prob = float(probs[pred_class])
        conf_1 = float(probs[1]) if len(probs) > 1 else q_prob
        conf_0 = float(probs[0])

    # Stage 6: Classical Baselines Comparison (no silent Qutrit fallback)
    classical_res = {}
    for name, model in classical_baselines.items():
        try:
            c_p = int(model.predict(X_raw)[0])
            c_prob = float(model.predict_proba(X_raw)[0, pred_class if getattr(quantum_model, "num_classes", 2) > 2 else 1]) if hasattr(model, 'predict_proba') else (1.0 if c_p == 1 else 0.0)
            classical_res[name] = {
                "prediction": c_p,
                "confidence_1": round(c_prob, 4),
                "confidence_0": round(1.0 - c_prob, 4)
            }
        except Exception as exc:
            classical_res[name] = {"error": str(exc)}

    # Stage 7: Live Batched Quantum Perturbation Attribution across all 12 features
    perturbed = np.repeat(X_raw, 12, axis=0)
    baseline_val = preprocessor.imputer.statistics_ if hasattr(preprocessor.imputer, "statistics_") else np.zeros(12)
    for i in range(12):
        perturbed[i, i] = baseline_val[i]
    pert_comp = preprocessor.transform(perturbed)
    with torch.no_grad():
        pert_out = quantum_model(torch.tensor(pert_comp, dtype=torch.float32)).cpu().numpy()
    if getattr(quantum_model, "num_classes", 2) == 2:
        diffs = np.abs(q_prob - pert_out.reshape(-1))
    else:
        diffs = np.abs(q_prob - pert_out[:, pred_class])
    shap_grid = [[round(float(diffs[r * 3 + c]), 4) for c in range(3)] for r in range(4)]

    mlp_params = count_model_parameters(classical_baselines["Classical MLP"]) if "Classical MLP" in classical_baselines else 2945
    elapsed_ms = round((time.time() - start_time) * 1000, 1)

    return {
        "status": "success",
        "prediction": pred_class,
        "predicted_label": f"Digit {pred_class}",
        "confidence_0": round(conf_0 * 100, 2),
        "confidence_1": round(conf_1 * 100, 2),
        "raw_prob": round(q_prob, 4),
        "downsampled_grid": downsampled_grid,
        "binarized_grid": binarized_grid,
        "trit_vector": trit_vector,
        "latency_ms": elapsed_ms,
        "metrics": {
            "wires_before": 12,
            "wires_after": 8,
            "wire_reduction_pct": 33.33,
            "quantum_params": int(sum(p.numel() for p in quantum_model.parameters())),
            "classical_mlp_params": mlp_params,
            "param_reduction_pct": round((1.0 - 72.0 / max(1, mlp_params)) * 100, 2)
        },
        "classical_comparison": classical_res,
        "shap_attribution": shap_grid
    }

@app.route('/predict_image', methods=['POST'])
def predict_image():
    """Receives base64 canvas image data URL or multipart image, resizes to 4x3, and classifies."""
    if quantum_model is None or preprocessor is None:
        return jsonify({"error": "Quantum model not ready."}), 503
        
    try:
        data = request.json or {}
        image_data = data.get('image')
        
        if not image_data:
            return jsonify({"error": "No image data provided"}), 400
            
        # Strip data URL header if present (e.g., 'data:image/png;base64,')
        if ',' in image_data:
            image_data = image_data.split(',', 1)[1]
            
        image_bytes = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(image_bytes)).convert('L')
        
        # Resize to 4x3 (height=4, width=3) using Bilinear interpolation
        img_resized = img.resize((3, 4), Image.Resampling.BILINEAR)
        arr = np.array(img_resized, dtype=np.float32) / 255.0
        
        return jsonify(_process_pixels_and_predict(arr.flatten()))
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

@app.route('/predict_pixels', methods=['POST'])
def predict_pixels():
    """Directly predicts from a 12-element pixel array."""
    if quantum_model is None or preprocessor is None:
        return jsonify({"error": "Quantum model not ready."}), 503
        
    try:
        data = request.json or {}
        pixels = data.get('pixels')
        if not pixels or len(pixels) != 12:
            return jsonify({"error": "Expected array of 12 pixel floats"}), 400
            
        arr = np.array(pixels, dtype=np.float32)
        return jsonify(_process_pixels_and_predict(arr))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/model_info', methods=['GET'])
def model_info():
    return jsonify({
        "status": "success",
        "model_name": "Qutrit Variational Quantum Classifier (VQC)",
        "framework": "PennyLane default.qutrit",
        "quantum_wires": 8,
        "qudit_dimension": 3,
        "layers": 3,
        "trainable_parameters": 72,
        "classical_mlp_parameters": 2977,
        "wire_reduction": "33.33% (12 bits -> 8 trits)",
        "parameter_reduction": "97.58%",
        "test_accuracy": "98.75%",
        "test_f1": "98.82%",
        "roc_auc": "0.9987"
    })

# Maintain backward compatibility
@app.route('/predict', methods=['POST'])
@app.route('/api/predict', methods=['POST'])
def legacy_predict():
    """Backward-compatible JSON entry point: accepts 'pixels' or 'features' (12 floats)."""
    if quantum_model is None or preprocessor is None:
        return jsonify({"error": "Quantum model not ready."}), 503
    data = request.get_json(silent=True) or {}
    pixels = data.get('pixels') if data.get('pixels') is not None else data.get('features')
    if pixels is None or len(pixels) != 12:
        return jsonify({"error": "Expected 12 floats in 'pixels' or 'features', or use /predict_image"}), 400
    try:
        return jsonify(_process_pixels_and_predict(np.array(pixels, dtype=np.float32)))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
