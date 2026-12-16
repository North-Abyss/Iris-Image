"""
Controlled scalability ablation runner (smoke gate + factor sweeps).

[WHAT]
Runs a four-model panel (Qutrit VQC, matched Qubit VQC, Logistic Regression,
Classical MLP 64-32) under an identical seed / split / feature configuration
and writes one JSON per cell with accuracy, macro-F1, wall-clock time, exact
parameter count and the full factor metadata.

[WHY]
The earlier v1 -> v2 comparison changed data size, epochs, LR schedule, readout
capacity and the Qubit input scale simultaneously, so its gains cannot be
attributed to scaling. This runner varies ONE factor at a time:
  Factor S: n_train in {250, 500, 1000, 2000} at epochs = 25.
  Factor E: epochs in {5, 15, 25, 40} at n_train = 1000.
Cells at (1000, 25) are reused from the existing v2 artifacts, never recomputed.

[NOTE]
C1 (Logistic Regression) has no SGD epochs; its budget is a solver-iteration
count (max_iter) and is labelled as such. C2 (sklearn MLP) uses Adam with a
constant learning_rate_init and no cosine schedule. CosineAnnealingLR applies
only to the two VQCs. No statistical significance is claimed from 3 seeds.
"""

import argparse
import csv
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
S_LEVELS = (250, 500, 1000, 2000)
E_LEVELS = (5, 15, 25, 40)
ANCHOR_N_TRAIN, ANCHOR_EPOCHS = 1000, 25
CSV_PATH = ROOT / "outputs" / "scaling_results.csv"
CSV_FIELDS = [
    "phase", "factor", "dataset", "model", "seed", "n_train", "epochs",
    "Accuracy", "MacroF1", "TrainTimeSec", "Params", "anchor_reused",
]


def find_v2_anchor(dataset: str, seed: int):
    """Return existing v2 (1000, 25) anchor artifact paths; never retrain."""
    root = ROOT / "models" / "gh_benchmarks_v2_final"
    return [
        str(path.relative_to(ROOT))
        for path in sorted(
            root.glob(f"benchmark-{dataset}-*-seed{seed}/models/run_*/metrics_summary.json")
        )
    ]


def load_anchor_metrics(dataset: str, seed: int, model: str):
    """Load (1000, 25) metrics from the committed v2 anchor (or local artifacts).

    Returns (metrics, path) or (None, None). CI has no local v2 artifacts, so the
    compact committed config is authoritative there; local runs prefer it too.
    """
    anchor_file = ROOT / "config" / "scaling_anchor_v2.json"
    if anchor_file.exists():
        payload = json.loads(anchor_file.read_text())
        entry = payload.get(dataset, {}).get(str(seed), {}).get(model)
        if entry and "Accuracy" in entry:
            return {
                "Accuracy": float(entry["Accuracy"]),
                "F1": float(entry["F1"]),
                "TrainTimeSec": float(entry["TrainTimeSec"]),
                "Params": int(entry["Params"]),
            }, str(anchor_file.relative_to(ROOT))
    for rel in find_v2_anchor(dataset, seed):
        if "radix_pack" not in rel:
            continue
        payload = json.loads((ROOT / rel).read_text())
        if model in QUANTUM_MODELS:
            raw = payload.get("qutrit_vqc" if model == "Qutrit VQC" else "qubit_vqc")
        else:
            raw = payload.get("classical", {}).get(model)
        if raw and "Accuracy" in raw:
            return {
                "Accuracy": float(raw["Accuracy"]),
                "F1": float(raw.get("F1", raw["Accuracy"])),
                "TrainTimeSec": float(raw.get("TrainTimeSec", 0.0)),
                "Params": int(raw["Params"]),
            }, rel
    return None, None


def build_cell(model, metrics, *, phase, dataset, seed, n_train, n_test, epochs, max_iter,
               factor, feature_mode, encoding, n_wires, num_classes, anchor_paths,
               anchor_path=None):
    """Emit the per-cell contract consumed by tests/test_scaling_smoke.py."""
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
        "budget_label": "solver-iteration budget" if model == "Logistic Regression" else "epochs",
        "feature_mode": feature_mode,
        "encoding": encoding,
        "n_wires": n_wires if model in QUANTUM_MODELS else None,
        "num_classes": num_classes,
        "Accuracy": float(metrics["Accuracy"]),
        "Macro-F1": float(metrics["F1"]),  # calculate_metrics macro-averages 10-class F1
        "F1": float(metrics["F1"]),
        "TrainTimeSec": float(metrics["TrainTimeSec"]),
        "Params": int(metrics["Params"]),
        "anchor_mode": "reuse-existing-v2" if anchor_path else "measured",
        "anchor_reused": anchor_path is not None,
        "anchor_recomputed": False,
        "anchor_paths": anchor_paths,
        "anchor_path": anchor_path,
    }


def append_csv(cell):
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not CSV_PATH.exists()
    with CSV_PATH.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow({
            "phase": cell["phase"],
            "factor": cell["factor"],
            "dataset": cell["dataset"],
            "model": cell["model"],
            "seed": cell["seed"],
            "n_train": cell["n_train"],
            "epochs": cell["epochs"],
            "Accuracy": cell["Accuracy"],
            "MacroF1": cell["Macro-F1"],
            "TrainTimeSec": cell["TrainTimeSec"],
            "Params": cell["Params"],
            "anchor_reused": cell["anchor_reused"],
        })


def train_cell(model, bundle, bundle_comp, X_qb_tr, X_qb_te, *, seed, epochs, max_iter,
               batch_size, lr, n_layers, n_wires):
    """Train one model on identical data; returns calculate_metrics-style dict."""
    num_classes = bundle.num_classes
    if model in QUANTUM_MODELS:
        set_seed(seed)
        cls = QutritClassifier if model == "Qutrit VQC" else QubitClassifier
        net = cls(n_wires=n_wires, n_layers=n_layers, num_classes=num_classes)
        X_tr = bundle_comp.X_train if model == "Qutrit VQC" else X_qb_tr
        X_te = bundle_comp.X_test if model == "Qutrit VQC" else X_qb_te
        metrics, _, _, _ = train_quantum_model(
            net, X_tr, bundle.y_train, X_te, bundle.y_test,
            num_classes=num_classes, epochs=epochs, batch_size=batch_size,
            lr=lr, label=model,
        )
        return metrics
    set_seed(seed)
    clf = (LogisticRegressionBaseline(random_state=seed, max_iter=max_iter)
           if model == "Logistic Regression"
           else MLPBaseline(random_state=seed, max_iter=max_iter))
    t0 = time.time()
    clf.fit(bundle.X_train, bundle.y_train)
    probs = clf.predict_proba(bundle.X_test)
    metrics = calculate_metrics(bundle.y_test, clf.predict(bundle.X_test), probs, num_classes)
    metrics["TrainTimeSec"] = round(time.time() - t0, 3)
    metrics["Params"] = count_model_parameters(clf)
    return metrics


def prepare_bundle(dataset, seed, n_train, n_test, feature_mode, encoding):
    loader_kind = {"fashion_multiclass": "fashion_mnist", "mnist_multiclass": "mnist"}.get(dataset, dataset)
    bundle = load_torchvision_multiclass(
        loader_kind, n_train=n_train, n_test=n_test, seed=seed, feature_mode=feature_mode,
    )
    preprocessor = Preprocessor(encoding_mode=encoding, n_wires=8)
    bundle_comp = preprocessor.fit_transform(bundle)
    X_qb_tr = preprocessor.transform_binary(bundle.X_train, max_bits=8)
    X_qb_te = preprocessor.transform_binary(bundle.X_test, max_bits=8)
    return bundle, bundle_comp, X_qb_tr, X_qb_te


def run_smoke(args):
    """Phase 0: 1 epoch, 50 samples, all four models, SHAP never invoked."""
    set_seed(args.seed)
    bundle, bundle_comp, X_qb_tr, X_qb_te = prepare_bundle(
        "fashion_mnist", args.seed, args.n_train, args.n_test, args.feature_mode, args.encoding
    )
    anchor_paths = find_v2_anchor("fashion_multiclass", args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    common = dict(
        phase="smoke", dataset="fashion_multiclass", seed=args.seed,
        n_train=args.n_train, n_test=args.n_test, epochs=args.epochs,
        max_iter=args.max_iter, factor="smoke", feature_mode=args.feature_mode,
        encoding=args.encoding, n_wires=8, num_classes=bundle.num_classes,
        anchor_paths=anchor_paths,
    )
    for name in ALL_MODELS:
        set_seed(args.seed)
        metrics = train_cell(
            name, bundle, bundle_comp, X_qb_tr, X_qb_te, seed=args.seed,
            epochs=args.epochs, max_iter=args.max_iter, batch_size=args.batch_size,
            lr=args.lr, n_layers=args.n_layers, n_wires=8,
        )
        cell = build_cell(name, metrics, **common)
        safe = name.replace(" ", "_").replace("(", "").replace(")", "")
        (out_dir / f"smoke_seed{args.seed}_n{args.n_train}_e{args.epochs}_{safe}.json").write_text(
            json.dumps(cell, indent=2)
        )
        print(f"  [{name}] Acc={cell['Accuracy']:.4f} Params={cell['Params']} Time={cell['TrainTimeSec']}s")
    print(f"Anchor artifacts reused (not recomputed): {len(anchor_paths)}")
    print(f"Phase 0 complete: {len(ALL_MODELS)} cells in {out_dir}")


def run_sweep(args):
    """Phases 1-3: one-factor-at-a-time cells; anchor reused, never recomputed."""
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    levels = (
        tuple(int(x) for x in args.levels.split(",") if x.strip())
        if args.levels
        else (S_LEVELS if args.factor == "S" else E_LEVELS)
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        cache = {}
        for level in levels:
            n_train = level if args.factor == "S" else ANCHOR_N_TRAIN
            epochs = ANCHOR_EPOCHS if args.factor == "S" else level
            is_anchor = (n_train == ANCHOR_N_TRAIN and epochs == ANCHOR_EPOCHS)
            anchor_paths = find_v2_anchor(args.dataset, seed)
            for model in models:
                metrics, anchor_path = None, None
                if is_anchor:
                    metrics, anchor_path = load_anchor_metrics(args.dataset, seed, model)
                if metrics is None:
                    if (seed, n_train, epochs) not in cache:
                        set_seed(seed)
                        cache[(seed, n_train, epochs)] = prepare_bundle(
                            args.dataset, seed, n_train, args.n_test,
                            args.feature_mode, args.encoding,
                        )
                    bundle, bundle_comp, X_qb_tr, X_qb_te = cache[(seed, n_train, epochs)]
                    # C1's budget is solver iterations; C2 max_iter tracks the epoch level.
                    max_iter = args.max_iter if model == "Logistic Regression" else (
                        level if args.factor == "E" and model in CLASSICAL_MODELS else args.max_iter
                    )
                    metrics = train_cell(
                        model, bundle, bundle_comp, X_qb_tr, X_qb_te, seed=seed,
                        epochs=epochs, max_iter=max_iter, batch_size=args.batch_size,
                        lr=args.lr, n_layers=args.n_layers, n_wires=8,
                    )
                cell = build_cell(
                    model, metrics, phase="sweep", dataset=args.dataset, seed=seed,
                    n_train=n_train, n_test=args.n_test, epochs=epochs,
                    max_iter=args.max_iter, factor=args.factor,
                    feature_mode=args.feature_mode, encoding=args.encoding,
                    n_wires=8, num_classes=10, anchor_paths=anchor_paths,
                    anchor_path=anchor_path,
                )
                safe = model.replace(" ", "_").replace("(", "").replace(")", "")
                path = out_dir / f"sweep_{args.factor}_{args.dataset}_seed{seed}_n{n_train}_e{epochs}_{safe}.json"
                path.write_text(json.dumps(cell, indent=2))
                append_csv(cell)
                tag = "ANCHOR" if anchor_path else "MEASURED"
                print(f"  [{tag}] {model} seed={seed} n={n_train} e={epochs} "
                      f"acc={cell['Accuracy']:.4f} t={cell['TrainTimeSec']}s")
        print(f"Sweep factor={args.factor} dataset={args.dataset} seed={seed} complete")


def main():
    parser = argparse.ArgumentParser(description="Iris-Image controlled scaling ablation runner")
    parser.add_argument("--phase", choices=["smoke", "sweep"], default="smoke")
    parser.add_argument("--out", default="models/scaling_ablation/smoke")
    parser.add_argument("--dataset", default="fashion_multiclass",
                        choices=["fashion_multiclass", "mnist_multiclass"])
    parser.add_argument("--factor", default="S", choices=["S", "E"])
    parser.add_argument("--levels", default=None,
                        help="Comma-separated override of factor levels (CI job sharding)")
    parser.add_argument("--seeds", default="42,123,2027")
    parser.add_argument("--models", default=",".join(ALL_MODELS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=50)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-iter", type=int, default=2000,
                        help="C1 solver-iteration budget; C2 max_iter default 2000")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--feature-mode", default="dct_12", choices=["dct_12", "center_crop", "bilinear"])
    parser.add_argument("--encoding", default="radix_pack", choices=["radix_pack", "native_ternary"])
    args = parser.parse_args()

    if args.phase == "smoke":
        run_smoke(args)
    else:
        run_sweep(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
