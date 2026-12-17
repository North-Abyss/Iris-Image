# Direct Pixel Ternary Encoding for Image Classification using a Qutrit VQC

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-Qutrit%20Simulation-ffd43b?logo=scikitlearn&logoColor=black)](https://pennylane.ai/)
[![License](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

> **Author:** Yuvanesh KS ([@North-Abyss](https://github.com/North-Abyss)) — Research & Engineering Project

---

## 📖 Technical Documentation Hub

Comprehensive engineering and theoretical documentation is available in the [`docs/`](docs/) directory:

* 🔬 **[Architecture & Quantum Theory](docs/ARCHITECTURE.md):** Mathematical formulation of the lossless $2^3 \to 3^2$ radix conversion, SU(3) subgroup rotations, CSUM ring entanglement, and Gell-Mann observable measurement.
* 🚀 **[Getting Started & Developer Guide](docs/GETTING_STARTED.md):** Environment setup, CLI training runner, Flask web dashboard launch, and interactive inference instructions.
* 📊 **[Explainability & Benchmarks](docs/EXPLAINABILITY_AND_BENCHMARKS.md):** Empirical comparison tables (Qutrit VQC vs. SVM, RF, XGBoost, MLP), parameter efficiency frontier, and Quantum Kernel SHAP stroke attribution analysis.
* 📈 **[Scaling & Long-Term Viability](docs/SCALING_AND_ABLATION.md):** Bundled `v1 → v2` comparison plus the controlled one-factor sweep (CI Run 49726929886) and the resolution-independent 33.3% wire-reduction law.

---

## 🌟 Overview & Lineage

This project implements a novel **Direct Pixel Ternary Encoding** pipeline for image classification using a **Qutrit Variational Quantum Classifier (VQC)**. By bypassing classical deep convolutional backbones and mapping raw image pixels directly into three-level quantum states (qutrits, $d=3$), we demonstrate an ultra-compact classification system with only **72 trainable parameters**.

This work represents the visual evolution of [**Q-Ternary VQC**](https://github.com/North-Abyss/Q-Ternary-VQC):
* **Foundational Project ([Q-Ternary VQC](https://github.com/North-Abyss/Q-Ternary-VQC)):** Pioneered radix-conversion ternary compression on tabular clinical data (Wisconsin Breast Cancer benchmark), demonstrating 87.72% accuracy with 72 parameters.
* **This Project (Iris-Image):** Scales the ternary quantum paradigm into 2D spatial image classification, introducing direct pixel downsampling, lossless radix encoding, and spatial explainability via Quantum Kernel SHAP.

### Key Highlights
1. **Zero-Parameter Preprocessing & Honest Loss Accounting:** Raw $28 \times 28$ images are reduced to 12 features via 2D-DCT (`dct_12`) or bilinear pooling (`center_crop` / `bilinear`). This dimensionality reduction and quantization step is **lossy**.
2. **Bijective $2^3 \to 3^2$ Register Packing (`radix_pack`):** Packs 12 binary bits into an 8-trit register ($1.5\times$ wire reduction, 12 $\to$ 8 wires) with zero *additional* loss beyond binarization—alongside a **`native_ternary`** ($\{0, 1, 2\}$) encoding track.
3. **Physically Valid Qutrit VQC (72 Parameters):** Uses `qml.THadamard` uniform superposition initialization before non-diagonal `TRX`/`TRY`/`TRZ` data re-uploading, native `qml.TAdd` ring entanglement, and `GellMann` ($\lambda_3, \lambda_8$) multi-class readout on PennyLane `default.qutrit`.
4. **Matched Qubit Baseline & Real Quantum Kernel SHAP:** Benchmarked across **3 random seeds** against a matched 8-wire Qubit VQC (`72` params), Logistic Regression (`130` params), SVM, Random Forest, XGBoost, and MLP (`64-32`), with Kernel SHAP computed directly on `QutritClassifier`.
5. **Interactive Web UI:** Includes a full-stack Flask application featuring a live drawing canvas, dynamic downsampler, and real-time quantum inference engine.

---

## 🏗️ Architecture

```
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌────────────────┐
│   Raw Input      │ →  │ 2D-DCT / Pool    │ →  │ Median / Tertile │ →  │ 2³→3² Packing   │ →  │ Qutrit VQC     │ → Class ŷ
│   (28×28 px)     │    │ (12 Features)    │    │ Quantization     │    │ or Native Trit  │    │ (THadamard+TAdd)│
└──────────────────┘    └──────────────────┘    └──────────────────┘    └─────────────────┘    └────────────────┘
                               (Lossy)                 (Lossy)             (1.5x Bijective)        (8 Wires, 72P)
```

---

## 📊 Multi-Seed Benchmark Results (3 Seeds: 42, 123, 2027)

Evaluated on **10-class MNIST & Fashion-MNIST** ($N_{\text{train}}=1{,}000, N_{\text{test}}=500$, `dct_12`, 25 epochs with `CosineAnnealingLR` and a matched `16 → 10` readout head = `242` total params) and **Binary MNIST** (`0 vs 1`, `bilinear`, `72` quantum params) with exact dynamic parameter counts:

| Model | Params / Nodes | Fashion-MNIST 10-Cls | MNIST 10-Cls | Binary MNIST (`0 vs 1`) |
| :--- | :---: | :---: | :---: | :---: |
| **Qubit VQC (Matched 8w, $\pi/2$)** | 242 / 72 | **53.00 ± 1.34%** | **37.07 ± 1.89%** | **93.33 ± 1.18%** |
| **Qutrit VQC ($d=3$, `radix_pack`)** | 242 / 72 | 39.60 ± 1.57% | 25.40 ± 1.14% | 76.67 ± 7.80% |
| **Qutrit VQC ($d=3$, `native_ternary`)** | 242 / 72 | 39.33 ± 2.74% | 20.13 ± 1.20% | — |
| **Logistic Regression** | 130 / 13 | **72.93 ± 2.11%** | 78.53 ± 2.38% | 98.75 ± 1.02% |
| **SVM (RBF)** | 16,264 / 759 | 70.93 ± 1.25% | 73.60 ± 1.56% | 97.92 ± 1.56% |
| **Random Forest** | 39,721 / 3,559 | 71.87 ± 1.39% | 73.40 ± 1.85% | 98.75 ± 1.02% |
| **XGBoost** | 16,469 / 666 | 70.33 ± 1.20% | 75.73 ± 2.22% | **99.17 ± 0.59%** |
| **Classical MLP (64-32)** | 3,242 / 2,945 | 72.67 ± 0.34% | **82.33 ± 1.25%** | **99.17 ± 0.59%** |

> *Matched-encoding note:* Qubit figures above pair with Qutrit `radix_pack`; the `native_ternary`-paired Qubit runs scored `52.33%` (Fashion-MNIST) and `37.87%` (MNIST). Parameter counts (support vectors / tree nodes) are measured at the stated `N_train`, not fixed model constants.

> *Honest finding:* Adding a matched `16 → 10` readout head, `CosineAnnealingLR`, and `1,000` training samples lifted Qutrit VQC from `25.60% → 39.60%` on Fashion-MNIST (`18.00% → 25.40%` on MNIST). However, once the Qubit VQC's $\pi$ symmetry trap was fixed ($\pi/2$), the 2-level Qubit VQC converged faster than the 3-level $SU(3)$ Qutrit VQC under a 25-epoch Adam budget (`53.00% vs. 39.60%`), while Qutrits retain $1.5\times$ fewer wires ($12 \to 8$, a 33.3\% reduction). Classical models remain ahead at `72.9–82.8%`.

> *One-factor sweep (CI Runs 49726929886 & 49800486992, 3 seeds `42, 123, 2027`):* Qutrit VQC mean accuracy rose **monotonically** from `31.87 ± 2.16%` (`250` samples) to `43.00 ± 2.60%` (`2,000`, `+11.13 pp`), and from `32.80 ± 2.27%` (`5` epochs) to `42.33 ± 1.75%` (`40`, `+9.53 pp`), resolving the single-seed (`42`) non-monotonic dips (`41.00% → 37.40%` and `41.80% → 37.40%`).
> It stayed below the matched Qubit VQC (`54.53%` max) and classical baselines (`74.53%–76.60%`) at **every** tested setting; Qubit VQC plateaued by `15` epochs on Fashion-MNIST (`53.20%` vs `52.93%` at `40`).
> These results are **consistent with** optimization budget limiting the qutrit circuit but do not establish it. Factor S changes samples *and optimizer steps* (fixed `25` epochs, batch `64`).
> Full tables and the confounded MLP 40-epoch drop note: [docs/SCALING_AND_ABLATION.md §6](docs/SCALING_AND_ABLATION.md).

---

## 📈 Showcase Visualizations

<div align="center">
  <img src="assets/graphs/accuracy_comparison.png" width="48%" alt="Accuracy Comparison">
  <img src="assets/graphs/efficiency_diff_scatter.png" width="48%" alt="Parameter Efficiency">
</div>
<br>
<div align="center">
  <img src="assets/graphs/training_loss_curve.png" width="48%" alt="Training Loss Convergence">
  <img src="assets/graphs/roc_curves.png" width="48%" alt="ROC Curves">
</div>
<br>
<div align="center">
  <img src="assets/graphs/shap_summary.png" width="48%" alt="SHAP Feature Importance">
  <img src="assets/graphs/cm_qutrit_vqc.png" width="48%" alt="Qutrit Confusion Matrix">
</div>

---

## ⚡ Quick Start

### 1. Installation
```bash
git clone https://github.com/North-Abyss/Iris-Image.git
cd Iris-Image
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Full Training Pipeline
```bash
chmod +x run.sh
./run.sh --train
```

### 3. Launch the Interactive Web Dashboard
```bash
./run.sh --app
```
Open [http://127.0.0.1:5000](http://127.0.0.1:5000) to draw digits and run live quantum predictions.

> **Fresh clones:** `models/*` (including `models/latest/` weights and `preprocessor.pkl`) is git-ignored. Run `./run.sh --train` once to generate local weights before `./run.sh --app`; the dashboard loads its checkpoint from `models/latest/` and will not work without it. `run.sh` reads `PYTHON_ENV` from `.env`, then falls back to `.venv` and `../QT/.venv` — no hardcoded private paths.

> **Lossless cluster tasks:** `mnist_cluster` / `fashion_cluster` use a 2-qutrit 3×3 patch network (`householder_state_prep` + batched 9×9 SU(3)) with a ≥60% accuracy gate. Generate their local weights with `/home/ksy/.venv/bin/python scripts/dev/train_simple_cluster.py --task mnist_multiclass` (and `fashion_multiclass`); models are git-ignored.

> **Unified pipeline tasks:** `mnist_unified` / `fashion_unified` combine 9 local 3² patch clusters, a 4-qutrit (3⁴=81) coupling cluster, continuous SU(3) re-uploading and cosine-margin separation. Train with `/home/ksy/.venv/bin/python scripts/dev/train_unified_cluster.py --task mnist_multiclass` (and `fashion_multiclass`); 3 seeds, ≥60% gate, <120s/seed.

---

## 📂 Repository Structure

```
├── LICENSE.md                       # CC BY-NC-SA 4.0
├── README.md                        # Project landing page
├── requirements.txt                 # Dependencies (PennyLane, PyTorch, Torchvision, SHAP, Flask)
├── run.sh                           # Unified runner (--train, --app, --test)
├── git-sync.sh                      # Rebase-aware CI-monitored Git sync
│
├── assets/                          # Visual assets & benchmark charts
│   └── graphs/                      #   Benchmark charts & training evidence
├── docs/                            # In-depth technical documentation
│   ├── README.md                    #   Documentation index
│   ├── ARCHITECTURE.md              #   Mathematical & quantum circuit formulation
│   ├── GETTING_STARTED.md           #   Developer & setup guide
│   ├── EXPLAINABILITY_AND_BENCHMARKS.md # Benchmark tables & SHAP attribution
│   └── SCALING_AND_ABLATION.md       #   Controlled v1→v2 scaling proof & wire-reduction law
│
├── src/                             # Core Python codebase
│   ├── main.py                      #   Pipeline orchestration entry point
│   ├── quantum/                     #   PennyLane Qutrit VQC & CSUM utilities
│   ├── data/                        #   MNIST loader & 2³ → 3² radix preprocessor
│   ├── classical/                   #   SVM, RF, XGBoost, MLP baselines
│   ├── evaluation/                  #   Metrics calculation & curve visualizers
│   ├── explainability/              #   Kernel SHAP attribution wrapper
│   └── api/                         #   Flask REST API & interactive drawing UI
│
├── tests/                           # Automated unittest suite
├── scripts/                         # Dev utilities, verification & training scripts
├── workspace/                       # Local scratchpad (git-ignored)
└── models/                          # Saved model weights & run history
```

---

## 📜 Citation

If you use this codebase, encoding algorithm, or simulation weights in your work, please cite:

```bibtex
@software{yuvanesh2026irisimage,
  title={Iris-Image: Direct Pixel Ternary Encoding for Image Classification Using a Qutrit Variational Quantum Classifier},
  author={Yuvanesh, KS},
  url={https://github.com/North-Abyss/Iris-Image},
  year={2026}
}
```

---

## ⚖️ License & Contact

* **Code & Weights:** Licensed under [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0)](LICENSE.md).
* **Author:** **Yuvanesh KS**
* **Email:** [yuvaneshkarunakaran@gmail.com](mailto:yuvaneshkarunakaran@gmail.com)
* **GitHub:** [@North-Abyss](https://github.com/North-Abyss)
