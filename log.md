# Engineering Log

## [2026-12-14 22:10] Unified Python Environment (`~/.venv`)
- **Goal:** Standardize Python scripts on the shared Python 3.14 environment (`source /home/ksy/.venv/bin/activate`).
- **Changes:** Added `PYTHON_HOME=/home/ksy/.venv` and `PYTHON_ENV=/home/ksy/.venv` to `.env`.
- **Why:** Keeps all `/mnt/sda5/Projects/` Python workflows on one unified `/home/ksy/.venv`.

## [2026-12-15 19:10] Physics, Benchmarking, SHAP, Citation & Type-Safety Overhaul
- **Goal:** Resolve all technical, physics, experimental, and citation faults identified in the IRIS 27 review and internal code audit.
- **Circuit Physics Fixes (`src/quantum/`):**
  - Added `qml.THadamard(wires=wire)` superposition initialization in Layer 0 of `QutritClassifier` before non-diagonal `TRX[0,1]`, `TRY[1,2]`, `TRZ[0,2]` data re-uploading (eliminating the $|0\rangle$ global-phase bug).
  - Replaced custom $9 \times 9$ `QutritUnitary` loop with PennyLane's native `qml.TAdd` ring entanglement and `qml.GellMann` (`index=3, 8`) multi-class readout with `diff_method="backprop"`.
  - Added matched `QubitClassifier` (`default.qubit`, 8 wires, 3 layers, 72 variational params, `Hadamard` + `CNOT` ring) for fair $d=3$ vs. $d=2$ comparison.
- **Data, Baselines & XAI (`src/data/`, `src/classical/`, `src/explainability/`, `src/api/`):**
  - Added 10-class **MNIST** and **Fashion-MNIST** loaders with zero-parameter `dct_12`, `center_crop`, and `bilinear` extractors, explicitly separating lossy quantization from bijective $2^3 \to 3^2$ register packing (`radix_pack` vs. `native_ternary`).
  - Added `LogisticRegressionBaseline`, fixed `MLPBaseline` to `(64, 32)` (`2,945` binary / `3,242` 10-class weights), and implemented dynamic `count_model_parameters()` across all classical models.
  - Replaced hardcoded SHAP arrays with real batched `XAIEngine` Kernel SHAP on `QutritClassifier` and live per-input perturbation attribution in `src/api/app.py`.
  - Resolved all 23 Pyrefly type-checker diagnostics across `loader.py`, `preprocessor.py`, `baselines.py`, `main.py`, and `app.py`.
- **Cloud Benchmark Matrix (`.github/workflows/benchmark_matrix.yml`):**
  - Triggered 15-job GitHub Actions matrix (Run ID `49552864583`: MNIST 10-class, Fashion-MNIST 10-class, Binary MNIST × `radix_pack` / `native_ternary` × 3 seeds `[42, 123, 2027]`, 15 epochs each).
- **Citations & Docs (`full-paper/references.bib`, `docs/ARCHITECTURE.md`):**
  - Corrected 4 invalid bibliography entries (`rocajerat2023qudit`, `cristiano2026qutrit`, `dong2022qtrq`, `rofail2025tncqr`) and aligned `docs/ARCHITECTURE.md` equations 1:1 with `src/`.
