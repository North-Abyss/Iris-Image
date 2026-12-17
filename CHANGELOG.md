# Changelog — Iris-Image

## [v2.1.0] - 2026-12-17
### Added
- **PT Governance & Organization:** Added `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `agent-memory.md`, `TODO.md`, `VERSION`, `CHANGELOG.md`, and consolidated utilities under `scripts/dev/`.
- **Lossless 2-Qutrit Cluster (`QutritSimpleCluster`):** Exact `3×3` patch Householder state prep + preserved norm + batched `9×9` `SU(3)` ops (`71.40%` MNIST, `68.60%` Fashion-MNIST, `472` params).
- **Interactive Web Studio Upgrades:** Multi-task switcher, `Live Test & K-Fold` (`StratifiedKFold` + 3-seed Qutrit folds + confusion matrix), and `Benchmarks & Scaling` SVG charts + view/table toggles.

## [v2.0.0] - 2026-12-16
### Added
- 3-seed `v2` benchmark matrix (`49575598980`) and 3-seed controlled one-factor scaling sweep (`49726929886` + `49800486992`).
- Automated `verify_scaling_tables.py` (`56` groups) and `cross_verify_claims.py` (`25/25` checks).
