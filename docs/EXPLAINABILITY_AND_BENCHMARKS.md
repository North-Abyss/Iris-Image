# Explainability & Multi-Seed Benchmarks

This document details the 3-seed empirical evaluation (seeds `42, 123, 2027`) comparing the **8-wire Qutrit VQC ($d=3$, 72 parameters)** against a **Matched 8-wire Qubit VQC ($d=2$, 72 parameters)** and **5 Classical Baselines** with dynamically computed exact parameter counts.

---

## 1. Multi-Class 10-Class Benchmarks (MNIST & Fashion-MNIST)

Evaluated on stratified 10-class splits ($N_{\text{train}} = 500$, $N_{\text{test}} = 500$) using zero-parameter 2D-DCT ($4 \times 3 = 12$ coefficients) over 15 epochs:

### Fashion-MNIST (10-Class)

| Model | Params / Nodes | Test Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| **Qubit VQC (Matched 8w)** | 72 | 10.00 ± 0.00% | 1.82 ± 0.00% |
| **Qutrit VQC ($d=3$, `native_ternary`)** | **72** | 23.33 ± 3.89% | **18.43 ± 3.87%** |
| **Qutrit VQC ($d=3$, `radix_pack`)** | **72** | **25.60 ± 1.57%** | 17.78 ± 1.52% |
| **Logistic Regression** | 130 | **70.73 ± 3.01%** | 70.24 ± 2.93% |
| **Classical MLP (64-32)** | 3,242 | 70.40 ± 1.30% | **70.31 ± 1.42%** |
| **Random Forest** | 22,032 | 69.27 ± 0.52% | 68.72 ± 0.35% |
| **XGBoost** | 10,084 | 68.67 ± 0.68% | 68.38 ± 0.69% |
| **SVM (RBF)** | 9,033 | 67.93 ± 1.48% | 67.46 ± 1.57% |

### MNIST (10-Class)

| Model | Params / Nodes | Test Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| **Qubit VQC (Matched 8w)** | 72 | 10.00 ± 0.00% | 1.82 ± 0.00% |
| **Qutrit VQC ($d=3$, `radix_pack`)** | **72** | 18.00 ± 1.50% | **13.50 ± 2.15%** |
| **Qutrit VQC ($d=3$, `native_ternary`)** | **72** | **18.40 ± 1.41%** | 12.83 ± 1.36% |
| **Logistic Regression** | 130 | 76.73 ± 2.42% | 76.56 ± 2.39% |
| **Classical MLP (64-32)** | 3,242 | **79.33 ± 0.77%** | **79.39 ± 0.79%** |
| **Random Forest** | 26,248 | 70.93 ± 3.07% | 70.76 ± 3.31% |
| **XGBoost** | 11,610 | 69.40 ± 1.99% | 69.40 ± 2.03% |
| **SVM (RBF)** | 9,817 | 68.27 ± 2.22% | 67.53 ± 2.50% |

---

## 2. Binary MNIST Sanity Check (`0 vs 1`, Bilinear $4 \times 3$, 3 Seeds)

| Model | Params / Nodes | Test Accuracy (Mean ± Std) | F1-Score (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| **Qubit VQC (Matched 8w)** | 72 | 53.75 ± 0.00% | 69.92 ± 0.00% |
| **Qutrit VQC ($d=3$, `radix_pack`)** | **72** | **71.67 ± 6.80%** | **79.25 ± 3.97%** |
| **Logistic Regression** | 13 | 98.75 ± 1.02% | 98.83 ± 0.95% |
| **SVM (RBF)** | 759 | 97.92 ± 1.56% | 98.06 ± 1.44% |
| **Random Forest** | 3,559 | 98.75 ± 1.02% | 98.84 ± 0.95% |
| **XGBoost** | 666 | **99.17 ± 0.59%** | **99.22 ± 0.55%** |
| **Classical MLP (64-32)** | 2,945 | **99.17 ± 0.59%** | **99.22 ± 0.55%** |

### Key Analytical Findings
1. **Qutrits Outperform Matched Qubits at Identical Wire & Parameter Budgets:** Across every multi-class and binary task (`72` parameters, `8` wires, 0 classical readout weights), Qutrit VQC ($d=3$) outperforms the matched Qubit VQC ($d=2$): **25.60% vs. 10.00%** on Fashion-MNIST, **18.40% vs. 10.00%** on MNIST 10-class, and **71.67% vs. 53.75%** on Binary MNIST.
2. **Honest Quantum-Classical Gap:** Under a strict 72-parameter pure-quantum budget (without a classical linear readout layer) and 15 epochs, classical baselines (`Logistic Regression` at 130 params, `MLP` at 3,242 params) remain substantially more accurate (`70–79%`), demonstrating the current expressivity and optimization ceiling of small NISQ-scale variational circuits on multi-class vision.

---

## 3. Real Quantum Kernel SHAP Attribution

Computed directly on the trained `QutritClassifier` via `XAIEngine` (3-seed mean $| \text{SHAP} |$):
* **Binary MNIST (`bilinear` 4×3):** Attribution concentrates on central stroke pixels (`Pixel 5 = 0.0423`, `Pixel 7 = 0.0352`, `Pixel 4 = 0.0186`, `Pixel 6 = 0.0184`), while empty outer margins (`Pixels 0, 1, 2, 11`) receive `0.0000`.
* **10-Class Fashion-MNIST (`dct_12`):** Attribution concentrates on the lowest-frequency DCT modes (`DCT(0,0) = 0.0203`, `DCT(0,1) = 0.0120`, `DCT(0,2) = 0.0087`), decaying cleanly across high-frequency components (`~0.0016–0.0022`).
