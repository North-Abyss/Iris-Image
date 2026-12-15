"""
=============================================================================
Designed and Engineered by: Yuvanesh KS (Alias: North-Abyss)
GitHub: https://github.com/North-Abyss
License: CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike)

Iris-Image Training & Evaluation Pipeline:
  - Supports MNIST 10-class, Fashion-MNIST 10-class, Binary MNIST, and CSV
  - Benchmarks Classical Baselines (LogReg, SVM, RF, XGBoost, MLP 64-32),
    Matched Qubit VQC (d=2), and Qutrit VQC (d=3)
  - Computes real Quantum Kernel SHAP attributions and exact parameter counts
=============================================================================
"""
import argparse
import datetime
import json
import os
import random
import time
from typing import Union
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from classical.baselines import count_model_parameters, get_all_baselines
from data.loader import load_csv_dataset, load_mnist_binary_dataset, load_torchvision_multiclass
from data.preprocessor import Preprocessor
from evaluation.metrics import calculate_metrics
from explainability.xai_engine import XAIEngine
from quantum.qubit_model import QubitClassifier
from quantum.qutrit_model import QutritClassifier


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_quantum_model(
    model: Union[QutritClassifier, QubitClassifier],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 0.03,
    label: str = "Qutrit VQC",
):
    """Trains a batched quantum classifier and returns metrics, probabilities, and loss history."""
    device = torch.device("cpu")
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss() if num_classes == 2 else nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32 if num_classes == 2 else torch.long)
    X_te_t = torch.tensor(X_test, dtype=torch.float32)

    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=batch_size, shuffle=True)
    losses = []
    t_start = time.time()

    for epoch in range(epochs):
        model.train()
        ep_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model.forward_logits(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item() * bx.size(0)
        avg_loss = ep_loss / len(X_tr_t)
        losses.append(float(avg_loss))
        scheduler.step(avg_loss)
        print(f"  [{label}] Epoch {epoch+1:02d}/{epochs} | Loss: {avg_loss:.4f} | Elapsed: {time.time()-t_start:.1f}s")

    train_time = time.time() - t_start
    model.eval()
    with torch.no_grad():
        probs = model(X_te_t).cpu().numpy()
    preds = (probs >= 0.5).astype(int) if num_classes == 2 else np.argmax(probs, axis=1)
    metrics = calculate_metrics(y_test, preds, probs, num_classes=num_classes)
    metrics["TrainTimeSec"] = round(train_time, 2)
    metrics["Params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return metrics, probs, preds, losses


def main():
    parser = argparse.ArgumentParser(description="Iris-Image Qutrit vs Qubit & Classical Benchmark Runner")
    parser.add_argument("--task", type=str, default="mnist_multiclass", choices=["mnist_multiclass", "fashion_multiclass", "mnist_binary", "csv"])
    parser.add_argument("--dataset-path", type=str, default="mnist", help="CSV path when --task csv")
    parser.add_argument("--feature-mode", type=str, default="dct_12", choices=["dct_12", "center_crop", "bilinear"])
    parser.add_argument("--encoding", type=str, default="radix_pack", choices=["radix_pack", "native_ternary"])
    parser.add_argument("--n-train", type=int, default=500)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-qubit", action="store_true", help="Train matched 8-wire Qubit VQC baseline")
    parser.add_argument("--shap-samples", type=int, default=15, help="Test samples for real Quantum Kernel SHAP (0 to skip)")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    print(f"=== Iris-Image Run | Task={args.task} | Feat={args.feature_mode} | Enc={args.encoding} | Seed={args.seed} ===")

    if args.task == "mnist_multiclass":
        bundle = load_torchvision_multiclass("mnist", n_train=args.n_train, n_test=args.n_test, seed=args.seed, feature_mode=args.feature_mode)
    elif args.task == "fashion_multiclass":
        bundle = load_torchvision_multiclass("fashion_mnist", n_train=args.n_train, n_test=args.n_test, seed=args.seed, feature_mode=args.feature_mode)
    elif args.task == "mnist_binary":
        bundle = load_mnist_binary_dataset(n_samples=400, img_size=(4, 3), seed=args.seed, feature_mode=args.feature_mode)
    else:
        bundle = load_csv_dataset(args.dataset_path, dataset_name=args.run_name or "Custom CSV", random_state=args.seed)

    num_classes = bundle.num_classes
    n_wires = 8
    preprocessor = Preprocessor(encoding_mode=args.encoding, n_wires=n_wires)
    bundle_comp = preprocessor.fit_transform(bundle)
    print(f"Loaded {bundle.dataset_name}: {bundle.X_train.shape} -> Compressed: {bundle_comp.X_train.shape} ({num_classes} classes)")

    # 1. Classical Baselines on identical raw features
    classical_results = {}
    classical_models = {}
    roc_dict = {}
    for clf in get_all_baselines(random_state=args.seed):
        t0 = time.time()
        clf.fit(bundle.X_train, bundle.y_train)
        y_pred = clf.predict(bundle.X_test)
        y_prob = clf.predict_proba(bundle.X_test)
        m = calculate_metrics(bundle.y_test, y_pred, y_prob, num_classes=num_classes)
        m["TrainTimeSec"] = round(time.time() - t0, 3)
        m["Params"] = count_model_parameters(clf)
        classical_results[clf.name] = m
        classical_models[clf.name] = clf
        roc_dict[clf.name] = y_prob[:, 1] if num_classes == 2 else y_prob
        print(f"  [Classical] {clf.name:22s} | Acc={m['Accuracy']:.2%} | F1={m['F1']:.2%} | Params={m['Params']}")

    # 2. Matched 8-wire Qubit VQC Baseline
    qubit_results = None
    qubit_losses = []
    if args.include_qubit:
        X_qb_tr = preprocessor.transform_binary(bundle.X_train, max_bits=n_wires)
        X_qb_te = preprocessor.transform_binary(bundle.X_test, max_bits=n_wires)
        qb_model = QubitClassifier(n_wires=n_wires, n_layers=args.n_layers, num_classes=num_classes)
        qb_m, qb_probs, _, qubit_losses = train_quantum_model(
            qb_model, X_qb_tr, bundle.y_train, X_qb_te, bundle.y_test,
            num_classes=num_classes, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, label="Qubit VQC (d=2)"
        )
        qubit_results = qb_m
        roc_dict["Qubit VQC (Matched 8w)"] = qb_probs
        print(f"  [Qubit VQC] Acc={qb_m['Accuracy']:.2%} | F1={qb_m['F1']:.2%} | Params={qb_m['Params']}")

    # 3. Qutrit VQC (d=3)
    qt_model = QutritClassifier(n_wires=n_wires, n_layers=args.n_layers, num_classes=num_classes)
    qt_m, qt_probs, qt_preds, qt_losses = train_quantum_model(
        qt_model, bundle_comp.X_train, bundle_comp.y_train, bundle_comp.X_test, bundle_comp.y_test,
        num_classes=num_classes, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, label="Qutrit VQC (d=3)"
    )
    roc_dict["Qutrit VQC (d=3)"] = qt_probs
    print(f"  [Qutrit VQC] Acc={qt_m['Accuracy']:.2%} | F1={qt_m['F1']:.2%} | Params={qt_m['Params']}")

    # Save run directory
    tag = args.run_name or f"{args.task}_{args.encoding}_seed{args.seed}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join("models", f"run_{tag}")
    graphs_dir = os.path.join(run_dir, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)

    # 4. Real Quantum Kernel SHAP directly on QutritClassifier
    shap_mean_abs = None
    if args.shap_samples > 0:
        print(f"Running real Quantum Kernel SHAP on {args.shap_samples} test samples...")
        xai = XAIEngine(qt_model, bundle.X_train, bundle.feature_names, preprocessor=preprocessor, output_dir=graphs_dir, num_classes=num_classes)
        shap_mean_abs = xai.explain_dataset(bundle.X_test, n_samples=args.shap_samples, nsamples_shap=24)

    torch.save(qt_model.state_dict(), os.path.join(run_dir, "qutrit_vqc_weights.pt"))
    joblib.dump(preprocessor, os.path.join(run_dir, "preprocessor.pkl"))
    joblib.dump(bundle.feature_names, os.path.join(run_dir, "feature_names.pkl"))
    for name, clf in classical_models.items():
        safe = name.replace(" ", "_").replace("(", "").replace(")", "").lower()
        joblib.dump(clf.model, os.path.join(run_dir, f"{safe}_baseline.pkl"))

    eval_data = {
        "task": args.task,
        "feature_mode": args.feature_mode,
        "encoding": args.encoding,
        "seed": args.seed,
        "num_classes": num_classes,
        "losses": qt_losses,
        "qubit_losses": qubit_losses,
        "original_dim": bundle.X_train.shape[1],
        "n_wires": n_wires,
        "roc_dict": roc_dict,
        "y_test": bundle.y_test,
        "q_preds": qt_preds,
        "q_probs": qt_probs,
        "X_train_selected": bundle.X_train,
        "X_test_selected": bundle.X_test,
        "feature_names": bundle.feature_names,
        "classical_results": classical_results,
        "qubit_results": qubit_results,
        "qutrit_results": qt_m,
        "shap_mean_abs": shap_mean_abs.tolist() if shap_mean_abs is not None else None,
    }
    joblib.dump(eval_data, os.path.join(run_dir, "eval_data.pkl"))

    summary = {
        "task": args.task,
        "feature_mode": args.feature_mode,
        "encoding": args.encoding,
        "seed": args.seed,
        "num_classes": num_classes,
        "classical": classical_results,
        "qubit_vqc": qubit_results,
        "qutrit_vqc": qt_m,
        "shap_mean_abs": eval_data["shap_mean_abs"],
    }
    with open(os.path.join(run_dir, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    latest_link = os.path.join("models", "latest")
    if os.path.exists(latest_link) or os.path.islink(latest_link):
        os.remove(latest_link)
    os.symlink(f"run_{tag}", latest_link)
    print(f"✅ Saved complete run to {run_dir}/")


if __name__ == "__main__":
    main()
