# Scaling & Long-Term Viability: Bundled `v1 → v2` Comparison & One-Factor Sweep

This document records a **bundled `v1 → v2` comparison** of the Iris-Image Qutrit VQC pipeline and a **controlled one-factor sweep** (§6) that varies samples and epochs separately. The `v1 → v2` gains are consistent with an *optimization and readout* bottleneck, not a fundamental representational limit. Between `v1` (CI run [`49552864583`](https://github.com/North-Abyss/Iris-Image/actions/runs/49552864583)) and `v2` (CI run [`49575598980`](https://github.com/North-Abyss/Iris-Image/actions/runs/49575598980)), only a small, explicit set of variables was changed; every reported number is the **mean over the same 3 random seeds (`42`, `123`, `2027`)**.

> **Headline:** With `+10` epochs and `+500` training samples (plus a matched readout head and the $\pi/2$ qubit input fix), Qutrit accuracy rose **$1.55\times$** (`25.60% → 39.60%`; best case `1.69\times$`) and the matched Qubit VQC rose **$5.30\times$** largely after its degenerate $\pi$ input was corrected. These bundled `v1 → v2` gains are **not** a controlled ablation; the one-factor sweeps in §6 test scaling directly.

---

## 1. Bundled `v1 → v2` Configuration Change (not a controlled ablation)

| Variable | `v1` | `v2` | Change |
| :--- | :--- | :--- | :--- |
| Training set size (10-class) | `500` | `1,000` | `2.0×` |
| Optimization budget | `15` epochs | `25` epochs | `1.67×` |
| LR schedule | `StepLR` | `CosineAnnealingLR(eta_min=1e-3)`, `lr=0.05` | smoother convergence |
| Readout capacity (10-class) | `0` classical weights (first 5 wires only) | matched `16 → 10` linear head (`170` weights; `242` total) | +expressive readout |
| Qubit input scaling | $\pi$ | $\pi/2$ | removes $\{0,\pi\}$ rotational degeneracy |
| Quantum variational weights | `72` | `72` (unchanged) | constant circuit footprint |

The quantum ansatz itself (8 wires, 3 layers, `THadamard` initialization, non-diagonal $\mathrm{SU}(3)$ re-uploading, `TAdd` ring entanglement, Gell-Mann readout) is held fixed. This isolates the gains to data scale, training budget, readout capacity, and the qubit angle fix.

---

## 2. Empirical Scaling Gains

### 2.1 Qutrit VQC ($d=3$)

| Encoding / Benchmark | `v1` | `v2` | Absolute gain | Relative gain |
| :--- | :---: | :---: | :---: | :---: |
| `radix_pack`, Fashion-MNIST 10-Cls | `25.60%` | **`39.60%`** | `+14.00 pp` | **`1.55×`** |
| `native_ternary`, Fashion-MNIST 10-Cls | `23.33%` | **`39.33%`** | `+16.00 pp` | **`1.69×`** |
| `radix_pack`, MNIST 10-Cls | `18.00%` | **`25.40%`** | `+7.40 pp` | **`1.41×`** |
| `radix_pack`, Binary MNIST (`0 vs 1`) | `71.67%` | **`76.67%`** | `+5.00 pp` | `1.07×` |

### 2.2 Matched Qubit VQC ($d=2$, 8 wires, $\pi/2$ in `v2`)

| Benchmark | `v1` | `v2` | Absolute gain | Relative gain |
| :--- | :---: | :---: | :---: | :---: |
| Fashion-MNIST 10-Cls | `10.00%` | **`53.00%`** | `+43.00 pp` | **`5.30×`** |
| MNIST 10-Cls | `10.00%` | **`37.07%`** | `+27.07 pp` | **`3.71×`** |
| Binary MNIST (`0 vs 1`) | `53.75%` | **`93.33%`** | `+39.58 pp` | `1.74×` |

The 10-class qubit gains are dominated by removing the $\pi$ symmetry trap: with `v1`'s $\pi$ scaling, binary inputs $\{0,1\}$ map to $\{0,\pi\}$, which are indistinguishable to $R_X$/$R_Z$. The $\pi/2$ fix maps them to non-degenerate $\{0,\pi/2\}$ angles, allowing cosine annealing and the readout head to convert the larger dataset into accuracy.

---

## 3. What the Evidence Supports — and What It Does Not

1. **`v1` was under-trained, not representational-dead.** Under-training (`15` epochs, `500` samples), a `0`-weight 10-class readout on the first 5 wires, and the qubit $\pi$ degeneracy are *consistent with* the lower `v1` numbers. None are limits of ternary encoding or $\mathrm{SU}(3)$ expressibility; all were removed in `v2` without changing the `72`-weight quantum circuit.

2. **Budget sensitivity across 3 seeds vs. single-seed variance.** In the bundled `v1 → v2` comparison both VQCs improved with larger budgets. Under a single seed (`42`), Qutrit VQC was **non-monotonic** (`41.00% → 37.40%` for `500 → 1,000` samples; `41.80% → 37.40%` for `15 → 25` epochs), whereas the full 3-seed mean (`42, 123, 2027`) in §6 is **monotonic** across both sweeps (`31.87% → 35.00% → 39.60% → 43.00%` over samples; `32.80% → 39.00% → 39.60% → 42.33%` over epochs). Gains at larger budgets are *consistent with* headroom under deeper ansätze and larger corpora; they do not establish the cause.

3. **A constant wire-reduction law.** The $2^3 \to 3^2$ bijection packs each 3-bit chunk into 2 trits, giving
   $$N_{\text{trits}} = \tfrac{2}{3} N_{\text{bits}}, \qquad \Delta W = \frac{12-8}{12} = 33.3\%.$$
   This ratio is resolution- and width-independent: any increase in image resolution or number of packed features preserves the **constant $33.3\%$ wire reduction** ($1.5\times$ fewer wires), so the packing advantage compounds with scale instead of eroding.

---

## 4. Honest Interpretation

Scaling does **not** erase the $d=2$ vs. $d=3$ trade-off, nor does it put the Qutrit VQC ahead. Under the 3-seed one-factor sweeps the Qutrit VQC peaked at $43.00 \pm 2.60\%$ ($2{,}000$ samples), below the matched Qubit VQC's $54.53\%$ and classical baselines ($74.53\%$–$76.60\%$) at **every** tested setting. These results are *consistent with* optimization budget limiting the qutrit circuit but do not establish it. Qutrits retain $1.5\times$ fewer wires ($33.3\%$ reduction), which becomes decisive as Hilbert-space width ($\mathcal{O}(3^N)$) constrains NISQ hardware.

---

## 5. Reproducibility

- Seeds: `42`, `123`, `2027` (identical across `v1` and `v2`).
- Pipelines: `run.sh` → `src/main.py`; CI matrix `.github/workflows/benchmark_matrix.yml`.
- Companion analysis: [Explainability & Benchmarks](EXPLAINABILITY_AND_BENCHMARKS.md), [Architecture & Quantum Theory](ARCHITECTURE.md).
- Paper discussion: §4.2 (*Scaling & Optimization Sensitivity*) of the local manuscript at `full-paper/main.tex` (compiled with `tectonic` to the 10-page LNEE limit).

---

## 6. Controlled One-Factor Scaling Sweep (CI Runs 49726929886 & 49800486992)

Generated from `outputs/ci_scaling_report/scaling_results_merged.csv` and verified programmatically by `scripts/dev/verify_scaling_tables.py` (tolerance `0.02 pp`). One variable at a time: **Factor S** changes `n_train` at fixed `25` epochs and batch size `64`, so it measures samples **and optimizer steps**; **Factor E** changes the epoch budget at fixed `n_train = 1,000`. All rows (Fast tier + Qutrit seed `42` from Run `49726929886`; Qutrit seeds `123, 2027` from Run `49800486992`) are `mean ± std` (sample std `ddof=1` via `statistics.stdev`, vs. `ddof=0` in the `v2` summary tables) over seeds `{42, 123, 2027}`. No significance is claimed from 3 seeds.

**Approved conclusion:** Across all 3 seeds (`42, 123, 2027`), Qutrit VQC mean accuracy rose **monotonically** with both sample count (`31.87% → 35.00% → 39.60% → 43.00%`, `+11.13 pp` across `250 → 2,000` samples) and epoch budget (`32.80% → 39.00% → 39.60% → 42.33%`, `+9.53 pp` across `5 → 40` epochs) — resolving the single-seed (`42`) non-monotonic dips (`41.00% → 37.40%` and `41.80% → 37.40%`) — yet stayed below the matched Qubit VQC (`54.53%` max) and classical baselines (`74.53%–76.60%`) at every setting. Qubit VQC plateaued by `15` epochs on Fashion-MNIST (`53.20%` at `15` vs `52.93%` at `40`). These results are **consistent with** optimization budget limiting the qutrit circuit but do not establish it.

> **MLP Factor E drop:** `MLP (64-32)` peaks at `25` epochs (`82.80%` MNIST, `72.53%` Fashion) and drops at `40` (`72.67%` MNIST, `70.73%` Fashion). This is **confounded**: the `25`-epoch row is the reused v2 anchor (`max_iter = 2000`, `3.3s`/`1.3s` train time), while the `40`-epoch row used `max_iter = 40` (`0.1s`). `early_stopping=False` also permits overfitting. Do not read the drop as a pure epoch effect.

### 6.1 Factor S — samples (and optimizer steps) at 25 epochs

| Factor | Dataset | Model | N_train | Epochs | Accuracy (mean ± std) | Macro-F1 (mean ± std) | TrainTimeSec | Seeds | Anchor reused |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S | fashion_multiclass | Classical MLP (64-32) | 250 | 25 | 68.93 ± 5.82% | 68.97 ± 5.33% | 0.5s | 3 (42,123,2027) | 0/3 |
| S | fashion_multiclass | Classical MLP (64-32) | 500 | 25 | 70.40 ± 1.59% | 70.31 ± 1.74% | 0.9s | 3 (42,123,2027) | 0/3 |
| S | fashion_multiclass | Classical MLP (64-32) | 1000 | 25 | 72.53 ± 0.46% | 72.60 ± 0.73% | 1.3s | 3 (42,123,2027) | 3/3 |
| S | fashion_multiclass | Classical MLP (64-32) | 2000 | 25 | 76.60 ± 0.00% | 76.40 ± 0.31% | 1.4s | 3 (42,123,2027) | 0/3 |
| S | fashion_multiclass | Logistic Regression | 250 | 25 | 68.13 ± 2.72% | 67.65 ± 2.51% | 0.0s | 3 (42,123,2027) | 0/3 |
| S | fashion_multiclass | Logistic Regression | 500 | 25 | 70.73 ± 3.69% | 70.24 ± 3.59% | 0.0s | 3 (42,123,2027) | 0/3 |
| S | fashion_multiclass | Logistic Regression | 1000 | 25 | 72.93 ± 2.58% | 72.59 ± 2.58% | 0.0s | 3 (42,123,2027) | 3/3 |
| S | fashion_multiclass | Logistic Regression | 2000 | 25 | 74.53 ± 2.72% | 74.17 ± 2.72% | 0.0s | 3 (42,123,2027) | 0/3 |
| S | fashion_multiclass | Qubit VQC | 250 | 25 | 47.67 ± 2.02% | 46.76 ± 2.90% | 5.6s | 3 (42,123,2027) | 0/3 |
| S | fashion_multiclass | Qubit VQC | 500 | 25 | 49.53 ± 0.31% | 48.14 ± 0.51% | 11.5s | 3 (42,123,2027) | 0/3 |
| S | fashion_multiclass | Qubit VQC | 1000 | 25 | 53.00 ± 1.64% | 51.92 ± 1.15% | 23.2s | 3 (42,123,2027) | 3/3 |
| S | fashion_multiclass | Qubit VQC | 2000 | 25 | 54.53 ± 2.14% | 52.90 ± 2.24% | 45.7s | 3 (42,123,2027) | 0/3 |
| S | fashion_multiclass | Qutrit VQC | 250 | 25 | 31.87 ± 2.16% | 28.80 ± 3.10% | 1210.0s | 3 (42,123,2027) | 0/3 |
| S | fashion_multiclass | Qutrit VQC | 500 | 25 | 35.00 ± 5.72% | 32.84 ± 4.67% | 2423.6s | 3 (42,123,2027) | 0/3 |
| S | fashion_multiclass | Qutrit VQC | 1000 | 25 | 39.60 ± 1.93% | 37.79 ± 2.08% | 2705.5s | 3 (42,123,2027) | 3/3 |
| S | fashion_multiclass | Qutrit VQC | 2000 | 25 | 43.00 ± 2.60% | 41.34 ± 3.08% | 8637.6s | 3 (42,123,2027) | 0/3 |
| S | mnist_multiclass | Classical MLP (64-32) | 250 | 25 | 74.67 ± 0.70% | 74.52 ± 0.85% | 1.5s | 3 (42,123,2027) | 0/3 |
| S | mnist_multiclass | Classical MLP (64-32) | 500 | 25 | 79.00 ± 1.25% | 79.08 ± 1.25% | 5.3s | 3 (42,123,2027) | 0/3 |
| S | mnist_multiclass | Classical MLP (64-32) | 1000 | 25 | 82.80 ± 1.51% | 82.83 ± 1.55% | 3.3s | 3 (42,123,2027) | 3/3 |
| S | mnist_multiclass | Classical MLP (64-32) | 2000 | 25 | 85.40 ± 1.40% | 85.38 ± 1.39% | 4.9s | 3 (42,123,2027) | 0/3 |
| S | mnist_multiclass | Logistic Regression | 250 | 25 | 72.67 ± 2.60% | 72.47 ± 2.60% | 0.0s | 3 (42,123,2027) | 0/3 |
| S | mnist_multiclass | Logistic Regression | 500 | 25 | 76.73 ± 2.97% | 76.56 ± 2.93% | 0.0s | 3 (42,123,2027) | 0/3 |
| S | mnist_multiclass | Logistic Regression | 1000 | 25 | 78.53 ± 2.91% | 78.33 ± 2.95% | 0.0s | 3 (42,123,2027) | 3/3 |
| S | mnist_multiclass | Logistic Regression | 2000 | 25 | 79.07 ± 1.62% | 78.91 ± 1.57% | 0.0s | 3 (42,123,2027) | 0/3 |
| S | mnist_multiclass | Qubit VQC | 250 | 25 | 30.60 ± 2.08% | 28.69 ± 2.46% | 6.6s | 3 (42,123,2027) | 0/3 |
| S | mnist_multiclass | Qubit VQC | 500 | 25 | 30.93 ± 4.39% | 29.33 ± 3.52% | 13.6s | 3 (42,123,2027) | 0/3 |
| S | mnist_multiclass | Qubit VQC | 1000 | 25 | 37.07 ± 2.31% | 35.90 ± 1.99% | 35.3s | 3 (42,123,2027) | 3/3 |
| S | mnist_multiclass | Qubit VQC | 2000 | 25 | 38.67 ± 3.43% | 37.40 ± 3.41% | 52.9s | 3 (42,123,2027) | 0/3 |

### 6.2 Factor E — epoch budget at 1,000 samples

| Factor | Dataset | Model | N_train | Epochs | Accuracy (mean ± std) | Macro-F1 (mean ± std) | TrainTimeSec | Seeds | Anchor reused |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E | fashion_multiclass | Classical MLP (64-32) | 1000 | 5 | 35.87 ± 1.33% | 28.84 ± 1.96% | 0.1s | 3 (42,123,2027) | 0/3 |
| E | fashion_multiclass | Classical MLP (64-32) | 1000 | 15 | 63.40 ± 1.78% | 61.20 ± 3.47% | 0.1s | 3 (42,123,2027) | 0/3 |
| E | fashion_multiclass | Classical MLP (64-32) | 1000 | 25 | 72.53 ± 0.46% | 72.60 ± 0.73% | 1.3s | 3 (42,123,2027) | 3/3 |
| E | fashion_multiclass | Classical MLP (64-32) | 1000 | 40 | 70.73 ± 2.72% | 70.08 ± 2.81% | 0.1s | 3 (42,123,2027) | 0/3 |
| E | fashion_multiclass | Logistic Regression | 1000 | 5 | 72.93 ± 2.58% | 72.59 ± 2.58% | 0.0s | 3 (42,123,2027) | 0/3 |
| E | fashion_multiclass | Logistic Regression | 1000 | 15 | 72.93 ± 2.58% | 72.59 ± 2.58% | 0.0s | 3 (42,123,2027) | 0/3 |
| E | fashion_multiclass | Logistic Regression | 1000 | 25 | 72.93 ± 2.58% | 72.59 ± 2.58% | 0.0s | 3 (42,123,2027) | 3/3 |
| E | fashion_multiclass | Logistic Regression | 1000 | 40 | 72.93 ± 2.58% | 72.59 ± 2.58% | 0.0s | 3 (42,123,2027) | 0/3 |
| E | fashion_multiclass | Qubit VQC | 1000 | 5 | 52.00 ± 0.87% | 49.99 ± 0.64% | 7.2s | 3 (42,123,2027) | 0/3 |
| E | fashion_multiclass | Qubit VQC | 1000 | 15 | 53.20 ± 0.53% | 52.10 ± 0.79% | 22.0s | 3 (42,123,2027) | 0/3 |
| E | fashion_multiclass | Qubit VQC | 1000 | 25 | 53.00 ± 1.64% | 51.92 ± 1.15% | 23.2s | 3 (42,123,2027) | 3/3 |
| E | fashion_multiclass | Qubit VQC | 1000 | 40 | 52.93 ± 2.00% | 52.03 ± 1.77% | 58.2s | 3 (42,123,2027) | 0/3 |
| E | fashion_multiclass | Qutrit VQC | 1000 | 5 | 32.80 ± 2.27% | 28.12 ± 3.40% | 866.5s | 3 (42,123,2027) | 0/3 |
| E | fashion_multiclass | Qutrit VQC | 1000 | 15 | 39.00 ± 2.55% | 35.38 ± 2.94% | 2608.5s | 3 (42,123,2027) | 0/3 |
| E | fashion_multiclass | Qutrit VQC | 1000 | 25 | 39.60 ± 1.93% | 37.79 ± 2.08% | 2705.5s | 3 (42,123,2027) | 3/3 |
| E | fashion_multiclass | Qutrit VQC | 1000 | 40 | 42.33 ± 1.75% | 39.93 ± 2.31% | 7629.3s | 3 (42,123,2027) | 0/3 |
| E | mnist_multiclass | Classical MLP (64-32) | 1000 | 5 | 20.40 ± 3.22% | 17.59 ± 3.40% | 0.0s | 3 (42,123,2027) | 0/3 |
| E | mnist_multiclass | Classical MLP (64-32) | 1000 | 15 | 48.07 ± 5.63% | 43.06 ± 6.63% | 0.1s | 3 (42,123,2027) | 0/3 |
| E | mnist_multiclass | Classical MLP (64-32) | 1000 | 25 | 82.80 ± 1.51% | 82.83 ± 1.55% | 3.3s | 3 (42,123,2027) | 3/3 |
| E | mnist_multiclass | Classical MLP (64-32) | 1000 | 40 | 72.67 ± 3.16% | 71.73 ± 3.75% | 0.1s | 3 (42,123,2027) | 0/3 |
| E | mnist_multiclass | Logistic Regression | 1000 | 5 | 78.53 ± 2.91% | 78.33 ± 2.95% | 0.0s | 3 (42,123,2027) | 0/3 |
| E | mnist_multiclass | Logistic Regression | 1000 | 15 | 78.53 ± 2.91% | 78.33 ± 2.95% | 0.0s | 3 (42,123,2027) | 0/3 |
| E | mnist_multiclass | Logistic Regression | 1000 | 25 | 78.53 ± 2.91% | 78.33 ± 2.95% | 0.0s | 3 (42,123,2027) | 3/3 |
| E | mnist_multiclass | Logistic Regression | 1000 | 40 | 78.53 ± 2.91% | 78.33 ± 2.95% | 0.0s | 3 (42,123,2027) | 0/3 |
| E | mnist_multiclass | Qubit VQC | 1000 | 5 | 32.53 ± 2.37% | 30.73 ± 2.95% | 7.0s | 3 (42,123,2027) | 0/3 |
| E | mnist_multiclass | Qubit VQC | 1000 | 15 | 36.13 ± 3.07% | 35.35 ± 2.95% | 21.0s | 3 (42,123,2027) | 0/3 |
| E | mnist_multiclass | Qubit VQC | 1000 | 25 | 37.07 ± 2.31% | 35.90 ± 1.99% | 35.3s | 3 (42,123,2027) | 3/3 |
| E | mnist_multiclass | Qubit VQC | 1000 | 40 | 38.00 ± 2.16% | 37.38 ± 1.89% | 55.9s | 3 (42,123,2027) | 0/3 |
