import argparse
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
from evaluation.visualizer import Visualizer


def generate_graphs_for_run(run_dir: str):
    eval_file = os.path.join(run_dir, "eval_data.pkl")
    graphs_dir = os.path.join(run_dir, "graphs")

    if not os.path.exists(eval_file):
        print(f"❌ Error: {eval_file} not found.")
        return False

    os.makedirs(graphs_dir, exist_ok=True)
    eval_data = joblib.load(eval_file)

    losses = eval_data.get("losses", [])
    original_dim = eval_data.get("original_dim", 12)
    n_wires = eval_data.get("n_wires", 8)
    roc_dict = eval_data.get("roc_dict", {})
    y_test = eval_data.get("y_test")
    q_preds = eval_data.get("q_preds")
    num_classes = eval_data.get("num_classes", 2)
    feature_names = eval_data.get("feature_names", [])
    shap_mean_abs = eval_data.get("shap_mean_abs")

    viz = Visualizer(output_dir=graphs_dir)
    if losses:
        viz.plot_training_loss(losses)
    viz.plot_compression_ratio(original_dim, n_wires)

    if num_classes == 2 and roc_dict and y_test is not None:
        viz.plot_roc_curves(roc_dict, y_test)
    if y_test is not None and q_preds is not None:
        viz.plot_confusion_matrix(y_test, q_preds, "Qutrit VQC")

    if shap_mean_abs is not None and len(feature_names) == len(shap_mean_abs):
        vals = np.array(shap_mean_abs)
        order = np.argsort(vals)
        plt.figure(figsize=(8, 4.5), dpi=300)
        plt.barh([feature_names[i] for i in order], vals[order], color="#1f77b4", edgecolor="black")
        plt.xlabel("Mean |SHAP Value| (Qutrit VQC)")
        plt.title("Quantum Kernel SHAP Feature Importance")
        plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, "shap_feature_importance.png"), dpi=300)
        plt.close()

    print(f"✅ Graph generation completed in {graphs_dir}/")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Graphs for a Run")
    parser.add_argument("--run-dir", type=str, required=True)
    args = parser.parse_args()
    generate_graphs_for_run(args.run_dir)
