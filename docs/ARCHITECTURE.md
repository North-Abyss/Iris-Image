# Architecture & Quantum Theory

This document provides the theoretical and mathematical foundations of the **Direct Pixel Ternary Encoding** and **Qutrit Variational Quantum Classifier (VQC)** framework.

---

## 1. High-Level Pipeline Architecture

The end-to-end framework maps raw grayscale imagery directly into multi-level quantum states and performs classification through four sequential stages:

```
┌─────────────────┐      ┌─────────────────────────┐      ┌─────────────────────────┐
│ Raw Input Image │ ───> │ Spatial Downsampling    │ ───> │ Adaptive Binarization   │
│  (28 × 28 px)   │      │ (4 × 3 Grid, 12 Pixels) │      │ (12-bit Vector X_bin)   │
└─────────────────┘      └─────────────────────────┘      └─────────────────────────┘
                                                                       │
                                                                       ▼
┌─────────────────┐      ┌─────────────────────────┐      ┌─────────────────────────┐
│ Classification  │ <─── │ Qutrit Variational      │ <─── │ Lossless 2³ → 3²        │
│ ŷ ∈ (0, 1)      │      │ Quantum Classifier (VQC)│      │ Radix Compression       │
└─────────────────┘      │ (8 Wires, 72 Parameters)│      │ (8-Trit Register |ψ⟩)   │
                         └─────────────────────────┘      └─────────────────────────┘
```

---

## 2. Feature Extraction, Quantization & Encoding Tracks

To evaluate quantum encoding without classical convolutional backbones (0 learned preprocessing weights):

1. **Zero-Parameter Feature Extraction:**
   A raw input image $X_{\text{raw}} \in \mathbb{R}^{28 \times 28}$ is mapped to a 12-dimensional descriptor via either top $4 \times 3$ low-frequency 2D-DCT coefficients (`dct_12`), center-cropped $20 \times 20$ bilinear pooling (`center_crop`), or direct $4 \times 3$ bilinear pooling (`bilinear`). Features are standardized across the training set (`StandardScaler`).
   *(Note: Both dimensionality reduction and subsequent quantization are **lossy**.)*

2. **Two Quantum Encoding Tracks:**
   * **`radix_pack` ($2^3 \to 3^2$):** Features are binarized against training-set per-feature medians ($x_i > \text{median}(\mathbf{X}_{\text{train}})_i$) to obtain a 12-bit vector $X_{\text{bin}} \in \{0, 1\}^{12}$, which is then **bijectively (losslessly) packed** into an 8-trit register ($1.5\times$ wire reduction with zero *additional* loss beyond binarization).
   * **`native_ternary` ($\{0, 1, 2\}$):** Top 8 features are quantized directly into 3-level ternary states using training-set tertiles ($q_{33}, q_{66}$) on 8 qutrit wires.

---

## 3. Lossless $2^3 \to 3^2$ Radix Conversion Algorithm

### Mathematical Proof of Lossless Mapping
Conventional quantum image processing requires one qubit per binary pixel ($N_{\text{qubits}} = 12$ wires), producing an exponential Hilbert space dimensionality of $2^{12} = 4,096$.

By transitioning to three-level quantum systems (qutrits, $d = 3$), the state capacity scales as $3^{N_{\text{qutrits}}}$. We leverage the fundamental radix inequality:
$$2^3 = 8 < 3^2 = 9$$

Because the numerical capacity of 2 ternary trits ($3^2 = 9$) strictly exceeds that of 3 binary bits ($2^3 = 8$), any 3-bit binary sequence can be bijectively embedded into 2 trits with **zero information loss**.

### Radix Transformation Formulation
The 12-bit vector $X_{\text{bin}}$ is partitioned into $M = 4$ independent 3-bit blocks:
$$B_k = [b_{3k}, b_{3k+1}, b_{3k+2}], \quad k \in \{0, 1, 2, 3\}$$

Each 3-bit block is converted to its integer magnitude:
$$I_k = \sum_{j=0}^{2} b_{3k+j} \cdot 2^{2-j} \in \{0, 1, \dots, 7\}$$

The integer $I_k$ is decomposed into a base-3 pair of trits $(t_{2k}, t_{2k+1})$:
$$t_{2k} = \lfloor I_k / 3 \rfloor \in \{0, 1, 2\}$$
$$t_{2k+1} = I_k \bmod 3 \in \{0, 1, 2\}$$

Because $\max(I_k) = 7 < 8$, the combination $(t_{2k}, t_{2k+1}) = (2, 2)$ (which equals 8 in base-3) is never addressed, guaranteeing that no state overflow occurs.

### Wire Reduction Metric
* **Standard Qubit Requirement:** 12 wires
* **Ternary Qutrit Requirement:** 8 wires
$$\Delta_{\text{wires}} = \frac{12 - 8}{12} = 33.33\% \text{ reduction}$$

---

## 4. Qutrit Variational Quantum Classifier (VQC)

The 8-trit sequence $T = [t_0, t_1, \dots, t_7]$ is initialized onto an 8-wire quantum register:
$$|\psi_0\rangle = \bigotimes_{w=0}^{7} |t_w\rangle \in (\mathbb{C}^3)^{\otimes 8}$$

### Variational Layer Structure
The ansatz comprises $L = 3$ identical variational layers on $W = 8$ qutrit wires:

#### 1. Uniform Superposition & Non-Diagonal Data Re-uploading
In Layer 0, every wire is initialized into a uniform qutrit superposition via the qutrit Hadamard (`qml.THadamard`) so that subsequent rotations do not collapse to an unobservable global phase on $|0\rangle$. Each layer then encodes input trits $t_w \in \{0, 1, 2\}$ ($\phi_w = t_w \cdot \frac{2\pi}{3}$) across $\mathrm{SU}(3)$ subspaces:
$$U_{\text{enc}}(t_w) = R_z^{[0,2]}(\phi_w) \cdot R_y^{[1,2]}(\phi_w) \cdot R_x^{[0,1]}(\phi_w)$$

#### 2. Trainable SU(3) Subgroup Rotations
Each wire applies three trainable subspace rotations (`TRX[0,1]`, `TRY[1,2]`, `TRZ[0,2]`):
$$U_{\text{var}}(\boldsymbol{\theta}_{l, w}) = R_{z}^{[0,2]}(\theta_{l,w,2}) \cdot R_{y}^{[1,2]}(\theta_{l,w,1}) \cdot R_{x}^{[0,1]}(\theta_{l,w,0})$$
* **Parameter Footprint:** $L \times W \times 3 = 3 \times 8 \times 3 = \mathbf{72 \text{ trainable parameters}}$.

#### 3. Native Controlled-SUM (`TAdd`) Ring Entanglement
Adjacent qutrits are entangled via PennyLane's native `qml.TAdd` gate in a periodic ring:
$$\text{TAdd} |a, b\rangle = |a, (a + b) \bmod 3\rangle, \quad a, b \in \{0, 1, 2\}$$
$$U_{\text{ent}} = \prod_{w=0}^{7} \text{TAdd}_{(w, (w+1) \bmod 8)}$$

---

## 5. Observable Measurement & Prediction

Measurement is performed on all 8 wires using the third Gell-Mann matrix ($\hat{\lambda}_3$):
$$\hat{\lambda}_3 = \begin{pmatrix} 1 & 0 & 0 \\ 0 & -1 & 0 \\ 0 & 0 & 0 \end{pmatrix}$$

The expectation value for wire $w$ is:
$$\langle \hat{\lambda}_3^{(w)} \rangle = \langle \psi_{\text{final}} | (\mathbb{I} \otimes \dots \otimes \hat{\lambda}_3^{(w)} \otimes \dots \otimes \mathbb{I}) | \psi_{\text{final}} \rangle \in [-1, 1]$$

The classification output $\hat{y} \in (0, 1)$ is evaluated via a collective sigmoid activation:
$$\hat{y} = \sigma\left(\sum_{w=0}^{7} \langle \hat{\lambda}_3^{(w)} \rangle\right) = \frac{1}{1 + \exp\left(-\sum_{w=0}^{7} \langle \hat{\lambda}_3^{(w)} \rangle\right)}$$

For binary tasks, optimization uses Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`); for 10-class tasks, both $\hat{\lambda}_3$ and $\hat{\lambda}_8$ are measured across all 8 wires into a matched `16 → 10` linear readout head (`242` total parameters) trained with `CrossEntropyLoss`. Both regimes use `Adam` ($\eta_0 = 0.05$ in `v2` / scaling runs; default `0.03` in `train_quantum_model`) with `CosineAnnealingLR(eta_min=1e-3)`.
