# Agent Memory — Iris-Image

> **Protocol:** Read `AGENTS.md` -> `agent-memory.md` -> `log.md`.

## 1. Project Identity

| Field | Value |
| :--- | :--- |
| **Project Name** | Iris-Image |
| **Stack & Platforms** | Python · PyTorch · PennyLane (`default.qutrit` / `default.qubit`) · scikit-learn · Flask |
| **Primary Branch** | `main` (`https://github.com/North-Abyss/Iris-Image`) |
| **Author** | **North-Abyss** (**Yuvanesh KS**) |

---

## 2. Directory Governance Map (PT-Aligned)

| Path | Purpose | Put Here | Never Put Here |
| :--- | :--- | :--- | :--- |
| `src/` | Core Application | `quantum/`, `classical/`, `data/`, `evaluation/`, `explainability/`, `api/`, `main.py`, `scaling_ablation.py` | Scratch scripts, datasets |
| `tests/` | Automated Tests | `test_app_smoke.py`, `test_cluster_net.py`, `test_scaling_smoke.py` | Non-test graph utilities |
| `scripts/` | Dev & Utility Scripts | `scripts/dev/` (`verify_scaling_tables.py`, `cross_verify_claims.py`, `train_simple_cluster.py`, graph generators) | Core runtime modules |
| `docs/` | Technical Documentation | `ARCHITECTURE.md`, `EXPLAINABILITY_AND_BENCHMARKS.md`, `GETTING_STARTED.md`, `SCALING_AND_ABLATION.md` | Raw logs, binary dumps |
| `config/` | Committed Configs | `scaling_anchor_v2.json` | Secrets, `.env` |
| `assets/` | Visual Assets | `assets/graphs/` (benchmark charts & training evidence) | Raw datasets |
| `tmp/` | Local Working Scratch | `Plans/`, `docs/`, `audit/`, `archive/` (kept out of public commits unless explicitly requested) | Production code |
| `workspace/` | Agent/Dev Scratchpad | Local experiments, archived scripts (`workspace/{tmp,archive,audit}/`) | Tracked production code |
| `models/` & `outputs/` | Artifacts & Reports | Local checkpoints, `ci_scaling_report/` | Unverified hand-edited numbers |
