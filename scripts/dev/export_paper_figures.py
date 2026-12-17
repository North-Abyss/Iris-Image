"""Generates publication-quality vector PDF and 1200 DPI PNG figures from verified benchmark runs."""
import glob
import json
import os
import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.size"] = 9
mpl.rcParams["axes.labelsize"] = 9.0
mpl.rcParams["axes.titlesize"] = 9.0
mpl.rcParams["xtick.labelsize"] = 8.0
mpl.rcParams["ytick.labelsize"] = 8.0
mpl.rcParams["legend.fontsize"] = 7.2


def export_all():
    out_dir = "full-paper/figures"
    os.makedirs(out_dir, exist_ok=True)

    with open("models/benchmark_summary.json") as f:
        summary = json.load(f)

    # Load seed-42 eval_data files for loss curves & binary ROC/CM
    def _load_eval(pattern):
        matches = sorted(glob.glob(f"models/gh_benchmarks_v2_final/**/{pattern}/eval_data.pkl", recursive=True))
        if not matches:
            raise FileNotFoundError(f"No eval_data.pkl found for {pattern}")
        return joblib.load(matches[0])

    ev_mnist_mc = _load_eval("run_mnist_multiclass_radix_pack_seed42")
    ev_fmnist_mc = _load_eval("run_fashion_multiclass_radix_pack_seed42")
    ev_bin = _load_eval("run_mnist_binary_radix_pack_seed42")

    # =========================================================================
    # FIG 2: WIRE REDUCTION & MULTI-CLASS LOSS CONVERGENCE (2-Panel)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.45), dpi=300)

    bars = ax1.bar(
        ["Binary\nQubits", "Ternary\nQutrits"],
        [12, 8],
        color=["#555555", "#1f77b4"],
        edgecolor="black",
        linewidth=1.2,
        hatch=["", "//"],
        width=0.48,
    )
    ax1.set_ylabel("Required Quantum Wires", fontweight="bold")
    ax1.set_ylim(0, 16)
    ax1.set_yticks([0, 3, 6, 8, 12, 15])
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.text(0, 6.0, "12 Wires\n(100%)", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    ax1.text(1, 4.0, "8 Wires\n(66.7%)", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    ax1.annotate(
        "1.5x Packing Density\n(12 bits → 8 trits)",
        xy=(1, 8.3),
        xytext=(0.5, 13.5),
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eef5fc", edgecolor="#1f77b4", lw=1.1),
        arrowprops=dict(arrowstyle="->", lw=1.2, color="#1f77b4", connectionstyle="arc3,rad=-0.12"),
    )
    ax1.set_title("(a) 2³ → 3² Register Packing", fontweight="bold", pad=6)

    ep_m = np.arange(1, len(ev_mnist_mc["losses"]) + 1)
    ax2.plot(ep_m, ev_mnist_mc["losses"], marker="o", ms=3.5, color="#1f77b4", lw=1.6, label="Qutrit VQC (MNIST 10-cls)")
    ax2.plot(ep_m, ev_fmnist_mc["losses"], marker="s", ms=3.5, color="#2ca02c", lw=1.6, label="Qutrit VQC (Fashion 10-cls)")
    if ev_mnist_mc.get("qubit_losses"):
        ax2.plot(ep_m, ev_mnist_mc["qubit_losses"], linestyle="--", color="#777777", lw=1.4, label="Matched Qubit VQC (MNIST)")
    ax2.set_xlabel("Training Epoch", fontweight="bold")
    ax2.set_ylabel("Cross-Entropy Loss", fontweight="bold")
    ax2.set_xticks(range(1, len(ep_m) + 1, 2))
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="best", fontsize=6.6, framealpha=0.92, edgecolor="#cccccc")
    ax2.set_title("(b) Multi-Class Training Loss (15 Epochs)", fontweight="bold", pad=6)

    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig2_compression_loss.pdf", bbox_inches="tight")
    plt.savefig(f"{out_dir}/fig2_compression_loss.png", dpi=1200, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # FIG 3: 3-SEED ACCURACY (QUTRIT VS QUBIT VS CLASSICAL) & PARAMS (2-Panel)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.55), dpi=300)

    models_order = [
        ("Qubit VQC (Matched 8w)", "Qubit\nVQC"),
        ("Qutrit VQC (d=3)", "Qutrit\nVQC"),
        ("Logistic Regression", "LogReg"),
        ("SVM (RBF)", "SVM"),
        ("Random Forest", "RF"),
        ("XGBoost", "XGB"),
        ("Classical MLP (64-32)", "MLP"),
    ]
    m_mnist = summary["mnist_multiclass__radix_pack"]["models"]
    m_fmnist = summary["fashion_multiclass__radix_pack"]["models"]

    x = np.arange(len(models_order))
    w = 0.36
    acc_m = [m_mnist[k]["acc_mean"] for k, _ in models_order]
    err_m = [m_mnist[k]["acc_std"] for k, _ in models_order]
    acc_f = [m_fmnist[k]["acc_mean"] for k, _ in models_order]
    err_f = [m_fmnist[k]["acc_std"] for k, _ in models_order]

    ax1.bar(x - w / 2, acc_m, w, yerr=err_m, capsize=2.5, label="MNIST 10-Class", color="#1f77b4", edgecolor="black", lw=0.8)
    ax1.bar(x + w / 2, acc_f, w, yerr=err_f, capsize=2.5, label="Fashion-MNIST 10-Class", color="#ff7f0e", edgecolor="black", lw=0.8, hatch="//")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in models_order], fontsize=7.0)
    ax1.set_ylabel("Test Accuracy (%) [3-Seed Mean±Std]", fontweight="bold")
    ax1.set_ylim(0, 95)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=6.8, framealpha=0.92)
    ax1.set_title("(a) 10-Class Benchmark (3 Seeds)", fontweight="bold", pad=6)

    markers = {
        "Qubit VQC (Matched 8w)": ("x", "#888888", 65),
        "Qutrit VQC (d=3)": ("*", "#1f77b4", 190),
        "Logistic Regression": ("P", "#2ca02c", 70),
        "SVM (RBF)": ("o", "#444444", 55),
        "Random Forest": ("s", "#666666", 55),
        "XGBoost": ("^", "#999999", 60),
        "Classical MLP (64-32)": ("D", "#222222", 50),
    }
    for k, short in models_order:
        mk, col, sz = markers[k]
        p_cnt = m_fmnist[k]["params"]
        acc_val = m_fmnist[k]["acc_mean"]
        ax2.scatter(p_cnt, acc_val, s=sz, marker=mk, color=col, edgecolors="black" if mk != "x" else None, lw=1.0, zorder=5, label=f"{short.replace(chr(10), ' ')} ({p_cnt:,})")
    ax2.set_xscale("log")
    ax2.set_xlabel("Exact Parameter / Node Count (Log Scale)", fontweight="bold")
    ax2.set_ylabel("Fashion-MNIST Accuracy (%)", fontweight="bold")
    ax2.set_ylim(0, 88)
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=6.2, framealpha=0.92)
    ax2.set_title("(b) Accuracy vs. Exact Parameter Count", fontweight="bold", pad=6)

    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig3_accuracy_efficiency.pdf", bbox_inches="tight")
    plt.savefig(f"{out_dir}/fig3_accuracy_efficiency.png", dpi=1200, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # FIG 4: BINARY SANITY CHECK DIAGNOSTICS (Confusion Matrix & ROC Curves)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.45), dpi=300)
    y_test_b = ev_bin["y_test"]
    q_preds_b = ev_bin["q_preds"]
    cm = confusion_matrix(y_test_b, q_preds_b)
    im = ax1.imshow(cm, cmap="Blues", alpha=0.85, interpolation="nearest")
    for i in range(2):
        for j in range(2):
            c_txt = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11, fontweight="bold", color=c_txt)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Digit 0", "Digit 1"], fontsize=8.0)
    ax1.set_yticklabels(["Digit 0", "Digit 1"], fontsize=8.0)
    ax1.set_xlabel("Predicted Label", fontweight="bold")
    ax1.set_ylabel("True Label", fontweight="bold")
    ax1.set_title("(a) Qutrit VQC Confusion Matrix (Seed 42)", fontweight="bold", pad=6)

    for name, y_prob in ev_bin["roc_dict"].items():
        if y_prob is not None:
            prob_1d = y_prob[:, 1] if np.ndim(y_prob) == 2 else y_prob
            fpr, tpr, _ = roc_curve(y_test_b, prob_1d)
            lw = 2.0 if "Qutrit" in name else 1.1
            ls = "-" if "Qutrit" in name else "--"
            ax2.plot(fpr, tpr, linestyle=ls, lw=lw, label=name)
    ax2.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.4)
    ax2.set_xlabel("False Positive Rate", fontweight="bold")
    ax2.set_ylabel("True Positive Rate", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=6.2, framealpha=0.92)
    ax2.set_title("(b) Binary MNIST ROC Curves (Seed 42)", fontweight="bold", pad=6)

    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig4_confusion_roc.pdf", bbox_inches="tight")
    plt.savefig(f"{out_dir}/fig4_confusion_roc.png", dpi=1200, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # FIG 5: REAL QUANTUM KERNEL SHAP ATTRIBUTION (FROM BENCHMARK SUMMARY)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 1.85), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.3]})

    shap_bin = np.array(summary["mnist_binary__radix_pack"]["shap_mean_abs"])
    pixel_grid = shap_bin.reshape(4, 3)
    im_shap = ax1.imshow(pixel_grid, cmap="YlGnBu", aspect="auto")
    vmax = float(pixel_grid.max())
    for r in range(4):
        for c in range(3):
            idx = r * 3 + c
            val = pixel_grid[r, c]
            txt_color = "white" if val > vmax * 0.55 else "black"
            ax1.text(c, r, f"P{idx} ({val:.3f})", ha="center", va="center", fontsize=7.0, fontweight="bold", color=txt_color)
    ax1.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    ax1.tick_params(which="minor", size=0)
    ax1.set_xticks([0, 1, 2])
    ax1.set_yticks([0, 1, 2, 3])
    ax1.set_xticklabels(["Col 0", "Col 1", "Col 2"], fontsize=7.2, fontweight="bold")
    ax1.set_yticklabels(["Row 0", "Row 1", "Row 2", "Row 3"], fontsize=7.2, fontweight="bold")
    ax1.set_title("(a) Real Quantum SHAP (Binary MNIST, 3-Seed Mean)", fontweight="bold", fontsize=8.0, pad=6)
    fig.colorbar(im_shap, ax=ax1, fraction=0.046, pad=0.04).ax.tick_params(labelsize=6.8)

    shap_f = np.array(summary["fashion_multiclass__native_ternary"]["shap_mean_abs"])
    dct_names = [f"DCT({r},{c})" for r in range(4) for c in range(3)]
    order = np.argsort(shap_f)
    bars = ax2.barh(np.arange(12), shap_f[order], color="#1f77b4", edgecolor="black", lw=0.6, height=0.65)
    ax2.set_yticks(np.arange(12))
    ax2.set_yticklabels([dct_names[i] for i in order], fontsize=6.5)
    ax2.set_xlabel("Mean |SHAP Value| (Qutrit VQC, Fashion-MNIST)", fontweight="bold", fontsize=7.2)
    ax2.set_xlim(0, float(shap_f.max()) * 1.25)
    ax2.grid(axis="x", linestyle="--", alpha=0.5)
    for bar in bars:
        bw = bar.get_width()
        ax2.text(bw + 0.0004, bar.get_y() + bar.get_height() / 2, f"{bw:.4f}", va="center", ha="left", fontsize=6.2)
    ax2.set_title("(b) Real Quantum SHAP (10-Class Fashion-MNIST)", fontweight="bold", fontsize=8.0, pad=6)

    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig5_shap_importance.pdf", bbox_inches="tight")
    plt.savefig(f"{out_dir}/fig5_shap_importance.png", dpi=1200, bbox_inches="tight")
    plt.close()
    print("✅ Exported all authentic figures to full-paper/figures/")


if __name__ == "__main__":
    export_all()
