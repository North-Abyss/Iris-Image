"""
Controlled scalability ablation runner (Phase 0 smoke gate).

[WHAT]
Runs a four-model panel (Qutrit VQC, matched Qubit VQC, Logistic Regression,
Classical MLP 64-32) under an identical seed / split / feature configuration
and writes one JSON per cell with accuracy, macro-F1, wall-clock time, exact
parameter count and the full factor metadata.

[WHY]
The earlier v1 -> v2 comparison changed data size, epochs, LR schedule, readout
capacity and the Qubit input scale simultaneously, so its gains cannot be
attributed to scaling. This runner varies ONE factor at a time. Phase 0 only
executes the smoke cell (1 epoch, 50 samples); Phases 1-3 require explicit
authorisation and are refused by --phase sweep.

[ANCHOR]
The (1000 samples, 25 epochs) v2 anchor is reused from
models/gh_benchmarks_v2_final/**/metrics_summary.json and is never recomputed.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from classical.baselines import (  # noqa: E402
    LogisticRegressionBaseline,
    MLPBaseline,
    count_model_parameters,
)
from data.loader import load_torchvision_multiclass  # noqa: E402
from data.preprocessor import Preprocessor  # noqa: E402
from evaluation.metrics import calculate_metrics  # noqa: E402
from main import set_seed, train_quantum_model  # noqa: E402
from quantum.qutrit_model import QutritClassifier  # noqa: E402
from quantum.qubit_model import QubitClassifier  # noqa: E402

QUANTUM_MODELS = ("Qutrit VQC", "Qubit VQC")
CLASSICAL_MODELS = ("Logistic Regression", "Classical MLP (64-32)")
ALL_MODELS = QUANTUM_MODELS + CLASSICAL_MODELS


def find_v2_anchor(dataset: str, seed: int):
    """Return existing v2 (1000, 25) anchor artifact paths; never retrain."""
    root = ROOT / "models" / "gh_benchmarks_v2_final"
    return [
        str(path.relative_to(ROOT))
        for path in sorted(
            root.glob(f"benchmark-{dataset}-*-seed{seed}/models/run_*/metrics_summary.json")
        )
    ]


def build_cell(model, metrics, *, phase, dataset, seed, n_train, n_test, epochs, max_iter,
               factor, feature_mode, encoding, n_wires, num_classes, anchor_paths):
    """Emit the exact per-cell contract consumed by tests/test_scaling_smoke.py."""
    return {
        "phase": phase,
        "factor": factor,
        "model": model,
        "dataset": dataset,
        "seed": seed,
        "n_train": n_train,
        "n_test": n_test,
        "epochs": epochs,
        "max_iter": max_iter,
        "batch_size": 64,
        "lr": 0.05,
        "scheduler": "CosineAnnealingLR(T_max=epochs, eta_min=1e-3)" if model in QUANTUM_MODELS
        else "none (sklearn Adam, constant learning_rate_init)",
        "feature_mode": feature_mode,
        "encoding": encoding,
        "n_wires": n_wires if model in QUANTUM_MODELS else None,
        "num_classes": num_classes,
        "Accuracy": float(metrics["Accuracy"]),
        "Macro-F1": float(metrics["F1"]),  # calculate_metrics uses macro averaging for 10-class
        "F1": float(metrics["F1"]),
        "TrainTimeSec": float(metrics["TrainTimeSec"]),
        "Params": int(metrics["Params"]),
        "anchor_mode": "reuse-existing-v2",
        "anchor_recomputed": False,
        "anchor_paths": anchor_paths,
    }


def run_smoke(args):
    """Phase 0: 1 epoch, 50 samples, all four models, SHAP never invoked."""
    set_seed(args.seed)
    bundle = load_torchvision_multiclass(
        "fashion_mnist", n_train=args.n_train, n_test=args.n_test,
        seed=args.seed, feature_mode=args.feature_mode,
    )
    num_classes = bundle.num_classes
    n_wires = 8
    preprocessor = Preprocessor(encoding_mode=args.encoding, n_wires=n_wires)
    bundle_comp = preprocessor.fit_transform(bundle)
    X_qb_tr = preprocessor.transform_binary(bundle.X_train, max_bits=n_wires)
    X_qb_te = preprocessor.transform_binary(bundle.X_test, max_bits=n_wires)

    anchor_paths = find_v2_anchor("fashion_multiclass", args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    common = dict(
        phase="smoke", dataset="fashion_multiclass", seed=args.seed,
        n_train=args.n_train, n_test=args.n_test, epochs=args.epochs,
        max_iter=args.max_iter, factor="smoke", feature_mode=args.feature_mode,
        encoding=args.encoding, n_wires=n_wires, num_classes=num_classes,
        anchor_paths=anchor_paths,
    )

    quantum_inputs = {
        "Qutrit VQC": (QutritClassifier, bundle_comp.X_train, bundle_comp.X_test),
        "Qubit VQC": (QubitClassifier, X_qb_tr, X_qb_te),
    }
    for name, (cls, X_tr, X_te) in quantum_inputs.items():
        set_seed(args.seed)
        model = cls(n_wires=n_wires, n_layers=args.n_layers, num_classes=num_classes)
        metrics, _, _, _ = train_quantum_model(
            model, X_tr, bundle.y_train, X_te, bundle.y_test,
            num_classes=num_classes, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, label=f"{name} (d=3)" if name == "Qutrit VQC" else f"{name} (d=2)",
        )
        cell = build_cell(name, metrics, **common)
        (out_dir / f"smoke_seed{args.seed}_n{args.n_train}_e{args.epochs}_{name.replace(' ', '_')}.json").write_text(
            json.dumps(cell, indent=2)
        )
        print(f"  [{name}] Acc={cell['Accuracy']:.4f} Params={cell['Params']} Time={cell['TrainTimeSec']}s")

    classical_factories = {
        "Logistic Regression": LogisticRegressionBaseline(random_state=args.seed, max_iter=args.max_iter),
        "Classical MLP (64-32)": MLPBaseline(random_state=args.seed, max_iter=args.max_iter),
    }
    for name, clf in classical_factories.items():
        set_seed(args.seed)
        t0 = time.time()
        clf.fit(bundle.X_train, bundle.y_train)
        y_pred = clf.predict(bundle.X_test)
        y_prob = clf.predict_proba(bundle.X_test)
        metrics = calculate_metrics(bundle.y_test, y_pred, y_prob, num_classes=num_classes)
        metrics["TrainTimeSec"] = round(time.time() - t0, 3)
        metrics["Params"] = count_model_parameters(clf)
        cell = build_cell(name, metrics, **common)
        (out_dir / f"smoke_seed{args.seed}_n{args.n_train}_e{args.epochs}_{name.replace(' ', '_').replace('(', '').replace(')', '')}.json").write_text(
            json.dumps(cell, indent=2)
        )
        print(f"  [{name}] Acc={cell['Accuracy']:.4f} Params={cell['Params']} Time={cell['TrainTimeSec']}s")

    print(f"Anchor artifacts reused (not recomputed): {len(anchor_paths)}")
    print(f"Phase 0 complete: {len(ALL_MODELS)} cells in {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Iris-Image controlled scaling ablation runner")
    parser.add_argument("--phase", choices=["smoke", "sweep"], default="smoke")
    parser.add_argument("--out", default="models/scaling_ablation/smoke")
    parser.add_argument("--dataset", default="fashion_multiclass",
                        choices=["fashion_multiclass", "mnist_multiclass"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=50)
    parser.add_argument("--n-test", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-iter", type=int, default=1,
                        help="C1 solver-iteration budget / C2 max_iter (NOT SGD epochs for C1)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--feature-mode", default="dct_12", choices=["dct_12", "center_crop", "bilinear"])
    parser.add_argument("--encoding", default="radix_pack", choices=["radix_pack", "native_ternary"])
    args = parser.parse_args()

    if args.phase == "sweep":
        print("Phase 1-3 sweeps are NOT RUN. Explicit authorisation required. Aborting.")
        return 2
    run_smoke(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
