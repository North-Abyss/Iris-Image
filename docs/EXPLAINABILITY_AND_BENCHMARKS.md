# Explainability & Multi-Seed Benchmarks

This document details the 3-seed empirical evaluation (seeds `42, 123, 2027`) comparing the **8-wire Qutrit VQC ($d=3$)** against a **Matched 8-wire Qubit VQC ($d=2$, non-degenerate $\pi/2$ input scaling)** and **5 Classical Baselines** with dynamically computed exact parameter counts. Both quantum models use `72` variational parameters (`8` wires × `3` layers × `3` rotation angles) for binary classification and `242` total parameters (`72` quantum + `16 → 10` linear readout head) for 10-class classification, trained with `CosineAnnealingLR` (`lr = 0.05` → `1e-3`) over `25` epochs.

---

## 1. Multi-Class 10-Class Benchmarks (MNIST & Fashion-MNIST)

Evaluated on stratified 10-class splits ($N_{\text{train}} = 1{,}000$, $N_{\text{test}} = 500$) using zero-parameter 2D-DCT ($4 \times 3 = 12$ coefficients) over 25 epochs:

### Fashion-MNIST (10-Class)

| Model | Params / Nodes | Test Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| **Qutrit VQC ($d=3$, `native_ternary`)** | **242** | 39.33 ± 2.74% | 38.33 ± 2.72% |
| **Qutrit VQC ($d=3$, `radix_pack`)** | **242** | **39.60 ± 1.57%** | 37.79 ± 1.70% |
| **Qubit VQC (matched 8w, $\pi/2$; binary features)** | 242 | 52.33 ± 1.27% | 51.02 ± 0.68% |
| **Qubit VQC (matched 8w, $\pi/2$; binary features)** | 242 | **53.00 ± 1.34%** | **51.92 ± 0.94%** |
| **Logistic Regression** | 130 | **72.93 ± 2.11%** | 72.59 ± 2.10% |
| **Classical MLP (64-32)** | 3,242 | 72.67 ± 0.34% | **72.71 ± 0.03%** |
| **Random Forest** | 39,721 | 71.87 ± 1.39% | 71.57 ± 1.41% |
| **SVM (RBF)** | 16,264 | 70.93 ± 1.25% | 70.69 ± 1.38% |
| **XGBoost** | 16,469 | 70.33 ± 1.20% | 70.17 ± 1.09% |

> Qubit rows are labelled by the *paired Qutrit encoding track*; Qubit inputs are binary in both cases. Parameter counts (support vectors / tree nodes) are measured at `N_train = 1,000`, not fixed model constants.

### MNIST (10-Class)

| Model | Params / Nodes | Test Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| **Qutrit VQC ($d=3$, `native_ternary`)** | **242** | 20.13 ± 1.20% | 16.49 ± 1.67% |
| **Qutrit VQC ($d=3$, `radix_pack`)** | **242** | **25.40 ± 1.14%** | **23.66 ± 0.75%** |
| **Qubit VQC (Matched 8w, `radix_pack`)** | 242 | 37.07 ± 1.89% | 35.90 ± 1.62% |
| **Qubit VQC (Matched 8w, `native_ternary`)** | 242 | **37.87 ± 2.42%** | **36.60 ± 2.30%** |
| **Logistic Regression** | 130 | 78.53 ± 2.38% | — |
| **Classical MLP (64-32)** | 3,242 | **82.33 ± 1.25%** | — |
| **XGBoost** | 18,540 | 75.73 ± 2.22% | — |
| **SVM (RBF)** | 18,168 | 73.60 ± 1.56% | — |
| **Random Forest** | 48,350 | 73.40 ± 1.85% | — |

---

## 2. Binary MNIST Sanity Check (`0 vs 1`, Bilinear $4 \times 3$, 3 Seeds)

| Model | Params / Nodes | Test Accuracy (Mean ± Std) | F1-Score (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| **Qutrit VQC ($d=3$, `radix_pack`)** | **72** | 76.67 ± 7.80% | 82.45 ± 4.81% |
| **Qubit VQC (Matched 8w)** | 72 | **93.33 ± 1.18%** | **93.61 ± 1.08%** |
| **Logistic Regression** | 13 | 98.75 ± 1.02% | — |
| **SVM (RBF)** | 759 | 97.92 ± 1.56% | — |
| **Random Forest** | 3,559 | 98.75 ± 1.02% | — |
| **XGBoost** | 666 | **99.17 ± 0.59%** | — |
| **Classical MLP (64-32)** | 2,945 | **99.17 ± 0.59%** | — |

### Key Analytical Findings
1. **Matched Readout + Cosine Annealing Substantially Lifts Both Quantum Models:** Scaling the training split to `1,000` samples, training for `25` epochs with `CosineAnnealingLR`, and adding a matched `16 → 10` linear readout head (`242` total parameters) raised Qutrit VQC accuracy from `25.60% → 39.60%` on Fashion-MNIST, `18.00% → 25.40%` on MNIST 10-class, and `71.67% → 76.67%` on Binary MNIST.
2. **Honest Qubit vs. Qutrit Optimization Tradeoff:** Once the Qubit VQC input-angle symmetry trap ($\pi \to \pi/2$) was fixed and both models shared an identical `16 → 10` readout head, the 2-level **Qubit VQC outperformed the 3-level Qutrit VQC** under a 25-epoch Adam budget (`53.00% vs. 39.60%` on Fashion-MNIST; `37.07%` `radix_pack`-paired / `37.87%` `native_ternary`-paired vs. `25.40%` on MNIST 10-class; `93.33% vs. 76.67%` on Binary MNIST). Optimizing non-commuting $SU(3)$ subspaces (`TRX[0,1]`, `TRY[1,2]`, `TRZ[0,2]`) exhibits a steeper, slower-converging loss landscape than 2-level $SU(2)$ rotations (`RX`, `RY`, `RZ`), even though Qutrits retain a $1.5\times$ wire packing advantage ($12 \to 8$ wires). *(Note: 3-seed `v2` tables above report population std `ddof=0`.)*
3. **Honest Quantum-Classical Gap:** Classical baselines (`Logistic Regression` at 130 params, `MLP` at 3,242 params) remain substantially stronger on 10-class 12-feature vision (`72.9–82.8%`), highlighting the optimization and expressivity ceiling of small NISQ variational circuits.

---

## 3. Real Quantum Kernel SHAP Attribution

Computed directly on the trained `QutritClassifier` via `XAIEngine` (3-seed mean $| \text{SHAP} |$):
* **Binary MNIST (`bilinear` 4×3):** Attribution concentrates on central stroke pixels (`Pixel 5 = 0.0437`, `Pixel 4 = 0.0264`, `Pixel 7 = 0.0175`, `Pixel 6 = 0.0101`), while empty outer margins (`Pixels 0, 1, 2, 11`) receive `0.0000`.
* **10-Class Fashion-MNIST (`dct_12`):** Attribution concentrates on the lowest-frequency DCT modes (`DCT 1 = 0.0396`, `DCT 0 = 0.0395`, `DCT 2 = 0.0335`), decaying cleanly across higher-frequency components (`0.0081–0.0154`).
