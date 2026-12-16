# Documentation Hub: Direct Pixel Ternary Encoding & Qutrit VQC

Welcome to the technical documentation for **Iris-Image**, an open-source Quantum Machine Learning (QML) framework implementing **Direct Pixel Ternary Encoding** and a **Qutrit Variational Quantum Classifier (VQC)** for parameter-efficient image recognition.

---

## 📚 Table of Contents

| Guide | Description |
| :--- | :--- |
| **[Architecture & Quantum Theory](ARCHITECTURE.md)** | Mathematical formulation of lossless $2^3 \to 3^2$ radix conversion, SU(3) subgroup rotations, CSUM ring entanglement, and Gell-Mann observables. |
| **[Getting Started & Developer Guide](GETTING_STARTED.md)** | Environment setup, training pipeline execution, Flask web dashboard launch, and interactive inference instructions. |
| **[Explainability & Benchmarks](EXPLAINABILITY_AND_BENCHMARKS.md)** | Empirical comparisons vs. classical ML models (SVM, RF, XGBoost, MLP), parameter efficiency frontier, and Quantum Kernel SHAP stroke attribution analysis. |
| **[Scaling & Long-Term Viability](SCALING_AND_ABLATION.md)** | Controlled `v1 → v2` ablation across 3 seeds: data/epoch/readout scaling gains and the constant 33.3% wire-reduction law for $2^3 \to 3^2$ packing. |

---

## 🔬 Core Innovations at a Glance

1. **Direct Pixel Preprocessing (No Classical CNN Backbone):**
   - High-resolution visual inputs ($28 \times 28$) are downsampled to a compact structural grid ($4 \times 3 = 12$ pixels) and binarized via adaptive median thresholding.
   - Eliminates resource-intensive classical convolutional neural network pre-training.

2. **Lossless $2^3 \to 3^2$ Radix Conversion:**
   - Compresses 12 binary bits into an 8-trit sequence ($d=3$).
   - Achieves an exact **33.33% reduction in quantum data carriers** (from 12 wires to 8 wires) with zero information loss.

3. **Compact Qutrit VQC (72 Trainable Weights):**
   - Built on PennyLane's `default.qutrit` simulation engine.
   - Employs 3 variational layers with 3-parameter SU(3) subspace rotations (`TRX[0,1]`, `TRY[1,2]`, `TRZ[0,2]`) and circular `TAdd` ring entanglement (`72` quantum weights; `242` total parameters with the `16 → 10` multi-class readout head).
   - Evaluated across 3 random seeds on 10-class Fashion-MNIST (`39.60 ± 1.57%`), 10-class MNIST (`25.40 ± 1.14%`), and Binary MNIST `0 vs 1` (`76.67 ± 7.80%`) with `33.3%` fewer quantum wires (`12 → 8`) than binary qubit encoding.

4. **Transparent Quantum Explainability (Quantum Kernel SHAP):**
   - Integrated KernelExplainer wrapper attributing quantum measurement shifts directly back to the spatial pixel grid, proving the model attends to authentic digit stroke contours.

---

## 🧬 Lineage: Evolution from Q-Ternary VQC

This project builds directly upon the foundational discoveries of [Q-Ternary VQC](https://github.com/North-Abyss/Q-Ternary-VQC):

* **Foundational Work (Q-Ternary VQC):** Pioneered radix-conversion ternary compression on tabular clinical datasets (Wisconsin Breast Cancer benchmark), demonstrating 87.72% accuracy with 72 parameters.
* **This Project (Iris-Image):** Scales the radix-conversion paradigm from 1D tabular records into 2D spatial visual data, establishing the first direct pixel-to-qutrit image classification pipeline without classical convolutional backbones.

---

## 📜 Citation

If you use this software or algorithm in your research, please cite:

```bibtex
@software{yuvanesh2026irisimage,
  title={Iris-Image: Direct Pixel Ternary Encoding for Image Classification Using a Qutrit Variational Quantum Classifier},
  author={Yuvanesh, KS},
  url={https://github.com/North-Abyss/Iris-Image},
  year={2026}
}
```
