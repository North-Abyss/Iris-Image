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

## [2026-12-15 22:30] Matched Quantum Readout, Cosine Annealing & v2 Matrix (`Run 49575598980`)
- **Goal:** Eliminate the Qubit $\pi$ input-angle symmetry trap, add a fair `16 → 10` linear readout head for 10-class quantum classification, and scale up training data (`1,000` train / `500` test) and epochs (`25` with `CosineAnnealingLR`).
- **Model & Training Upgrades (`src/quantum/qutrit_model.py`, `src/quantum/qubit_model.py`, `src/main.py`):**
  - Added `nn.Linear(n_wires * 2, num_classes)` (`16 → 10`, `170` weights; `242` total params for 10-class, `72` for binary) to both `QutritClassifier` and `QubitClassifier`.
  - Fixed `QubitClassifier` `input_scale` from $\pi$ to $\pi/2$ so binary inputs $\{0, 1\}$ map to non-degenerate angles $\{0, \pi/2\}$.
  - Replaced `StepLR` with `CosineAnnealingLR(T_max=epochs, eta_min=1e-3)` at `lr=0.05`.
- **Verified `v2` Matrix (`gh run 49575598980`, 15/15 jobs succeeded):**
  - Fashion-MNIST 10-class: Qutrit VQC `39.60 ± 1.57%` (`radix_pack`), Qubit VQC `53.00 ± 1.34%`, Logistic Regression `72.93 ± 2.11%`, MLP `72.67 ± 0.34%`.
  - MNIST 10-class: Qutrit VQC `25.40 ± 1.14%` (`radix_pack`), Qubit VQC `37.87 ± 2.42%`, MLP `82.33 ± 1.25%`.
  - Binary MNIST (`0 vs 1`): Qutrit VQC `76.67 ± 7.80%`, Qubit VQC `93.33 ± 1.18%`, MLP/XGBoost `99.17 ± 0.59%`.
  - Regenerated publication figures (`fig2`–`fig5`) in `full-paper/figures/` and synced `showcase_graphs/`.

## [2026-12-15 23:00] Data Ignore Cleanup, Scaling Proof & `gitsync.sh` v0.6.0
- **Goal:** Keep downloaded datasets out of Git, document the `v1 → v2` scaling evidence, and modernize the sync script.
- **Git Hygiene (`.gitignore`):** Replaced `data/MNIST/` with `data/*` and placed `!data/.gitkeep` *after* it so every dataset download (`MNIST/`, `FashionMNIST/`, …) is ignored while the tracked `data/.gitkeep` is preserved.
- **Scaling Proof (`docs/SCALING_AND_ABLATION.md`):** Added a 3-seed controlled ablation table (`500 → 1,000` samples, `15 → 25` epochs, `StepLR → CosineAnnealingLR`, `16 → 10` readout head, $\pi \to \pi/2$ qubit fix) documenting Qutrit gains (`25.60% → 39.60%`, `1.55×`) and matched-Qubit gains (`10.00% → 53.00%`, `5.30×`), plus the resolution-independent 33.3% wire-reduction law. Linked it from `README.md` and `docs/README.md`.
- **Paper (`full-paper/main.tex`, §4.2):** Added a concise *Scaling & Optimization Sensitivity* paragraph; `tectonic` recompiles cleanly to the 10-page LNEE limit.
- **Tooling (`gitsync.sh`):** Upgraded to the Universal `v0.6.0` structure from `../PT/git-sync.sh` — `--sync`, `-m/--message`, `-b/--branch`, `-t/--tag`, `--skip-ci`, `--watch`, `-v/--version`, `-h/--help`, rebase-aware pull/push, and `gh run watch` on `benchmark_matrix.yml`.
- **Why:** Makes the scaling argument auditable and keeps the public repo free of multi-GB dataset artifacts while preserving a single-command, CI-aware publish workflow.

## [2026-12-15 23:45] Phase 0 Smoke Gate — Controlled Scaling Runner (budget-limited)
- **Goal:** Prove the four-model harness works before authorising any expensive sweep; keep the v1→v2 wording fixes frozen pending explicit "go".
- **Changes:** Added `src/scaling_ablation.py` (reuses `main.py::train_quantum_model`, reuses the existing v2 `(1000, 25)` anchor artifacts without recomputing; `--phase sweep` deliberately refuses to run) and `tests/test_scaling_smoke.py` (stdlib `unittest`, no new dependency). Added backward-compatible `max_iter` kwargs to `LogisticRegressionBaseline` and `MLPBaseline` (defaults unchanged at `1000`/`2000`). Marked only Phase 0 complete in `tmp/Plan-Scalability-Ablation-15-Dec.md`; `full-paper/main.tex` untouched; audit edits #1–#16 not applied.
- **Why:** The prior v1→v2 story bundled four variables plus a qubit bug fix, so it could not support a scaling claim. A one-factor-at-a-time runner with a passing smoke gate prevents a broken harness from producing misleading slopes. C1 is labelled "solver-iteration budget", not epochs; Q1 is kept sequential (one process, ~3.5 GiB free RAM).
- **Verified:** RED: `python3 -m py_compile src/scaling_ablation.py src/classical/baselines.py` exit `1` (file absent); `python3 -m unittest tests/test_scaling_smoke.py -v` exit `1`, 2 failures. GREEN: same py_compile exit `0`; unittest exit `0` (2 tests, `42.868s`), Params `242/242/130/3242` and required JSON keys present; `git diff --exit-code -- run.sh` exit `0`; `bash -n gitsync.sh` exit `0`; `./gitsync.sh --version` → `v0.6.0`; `git status --ignored -s data/` shows only `!!` dataset dirs; `tectonic main.tex` exit `0`, 0 errors, `10` pages. No significance claim from 3 seeds.

## [2026-12-16 00:30] Audit Fixes + GitHub Actions Scaling Sweeps (laptop off)
- **Goal:** Apply the 16 verified wording/math corrections and move Phases 1–2 of the controlled scaling ablation to GitHub Actions so compute continues after the laptop is shut down.
- **Changes:** `README.md`, `docs/README.md`, `docs/EXPLAINABILITY_AND_BENCHMARKS.md`, `docs/SCALING_AND_ABLATION.md`, `full-paper/main.tex` §4.2: `18.40% → 18.00%`, radix-matched Qubit MNIST `37.87% → 37.07%` (native `37.87%` footnoted), "nearly doubled" → `1.55×`, "controlled ablation" → bundled, "modest compute" → measured wall-clock, SHAP naming standardised, parameter counts labelled data-dependent. Extended `src/scaling_ablation.py` with `--factor/--levels/--seeds/--models` sweeps and a committed v2 anchor (`config/scaling_anchor_v2.json`) so `(1000, 25)` is never recomputed; added `scripts/dev/build_scaling_report.py` and `.github/workflows/scaling_ablation.yml` (smoke gate → fast matrix 3 seeds × 2 datasets × 2 factors → 4 Q1 shards at seed 42 → merged report artifact).
- **Why:** Local Q1 calibration was `~23s` for 50 samples/1 epoch, making the full grid multi-hour; GitHub runners are ~3× faster and keep running unattended. The wording fixes stop the repo from overclaiming a bug fix as scaling and from publishing two conflicting MNIST numbers.
- **Verified:** `python3 -m py_compile src/scaling_ablation.py src/classical/baselines.py` exit `0`; `python3 -m unittest tests/test_scaling_smoke.py -v` exit `0` (3 tests, including the v2 anchor contract); local runner smoke produced Params `242/242/130/3242`; `full-paper/main.tex` recompiled with `tectonic` (0 errors, 10 pages) after the §4.2 rewrite; anchor file contains both datasets × 3 seeds × 4 models. Q1 kept sequential in CI (`max-parallel: 2`, one seed per shard), C1 still labelled solver-iteration budget, no significance claim from 3 seeds.

## [2026-12-16 16:00] CI Run 49726929886 Integration, Live Demo Fix & Verification Suite
- **Goal:** Integrate the completed GitHub Actions `scaling-report` with strictly calibrated claims, make the Flask demo verifiable (including a non-constant-output guard), and programmatically cross-check CSV against Markdown before the final public sync.
- **Changes:** `docs/SCALING_AND_ABLATION.md` §6 populated programmatically from `outputs/ci_scaling_report/scaling_results_merged.csv` (56 groups, Factor S = samples **and optimizer steps**, Factor E = epochs, single-seed Qutrit footnote, confounded MLP 40-epoch note); title/§3/§4 rewritten to state Qutrit non-monotonicity, "consistent with" (not causal), and absolute ordering (`44.40%` Qutrit < `54.53%` Qubit < `74.53–76.60%` classical). `README.md` gained the 4-line approved-conclusion summary plus a fresh-clone checkpoint note. `full-paper/main.tex` §4.2 gained a compact one-factor paragraph; §6 prose tightened and figure widths reduced to keep **10 pages**. `run-app.sh` now reads `PYTHON_ENV` from `.env` before `.venv`/`../QT/.venv` (no hardcoded `/home/ksy/.venv`). `src/api/app.py`: explicit template/static folders, working `/api/predict` alias, and legacy `features`/`pixels` handling. New `scripts/dev/verify_scaling_tables.py` and `tests/test_app_smoke.py`.
- **Why:** The reported "304 warnings / 1 error" were traced: the real local error was `python3` resolving to `/usr/bin/python3` without xgboost (use `/home/ksy/.venv/bin/python`); CI annotations are 1 Node-20 deprecation warning per job (checkout/setup-python v4/v5); `tectonic` emits overfull-hbox warnings but 0 errors. The demo had two genuine faults — `GET /` returned 500 when the app was imported (Flask root path) and `/api/predict` did not exist — both fixed so the smoke test is non-vacuous.
- **Verified:** `/home/ksy/.venv/bin/python -m unittest tests.test_app_smoke -v` → 3 tests, `9.413s`, exit `0`, including `abs(prob_bar − prob_ring) > 1e-3`; `python3 scripts/dev/verify_scaling_tables.py` → `PASS: 56 groups`, exit `0`; `tectonic` → exit `0`, 0 errors, `Pages: 10`; `bash -n run-app.sh` → exit `0`; checkpoint `models/latest/{preprocessor.pkl,qutrit_vqc_weights.pt}` present; `git status --ignored -s data/ .env full-paper/ outputs/ models/` confirmed private paths ignored. CI Run `49726929886`: completed/success, 18 jobs green, `scaling-report` artifact merged.
