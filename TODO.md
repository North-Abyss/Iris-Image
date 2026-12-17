# Project Task Tracker — Iris-Image

## Completed
- [x] `v2` 3-seed benchmark matrix (`49575598980`) & figure generation
- [x] Controlled one-factor scaling sweep (`49726929886` + Phase 3 `49800486992`, 56 × 3-seed groups)
- [x] Multi-task Flask studio (`mnist_binary`, `mnist_multiclass`, `fashion_multiclass`, `Live Test & K-Fold`, `Benchmarks & Scaling` SVG charts)
- [x] PT-style organization (`scripts/dev/`, `tests/`, `assets/graphs/`, `workspace/`, `AGENTS.md`, `agent-memory.md`, `CHANGELOG.md`, `VERSION`, unified `run.sh`, `git-sync.sh`)
- [x] Lossless 2-qutrit `QutritSimpleCluster` (`71.40%` MNIST, `68.60%` Fashion-MNIST, `472` params)

## Next / Optional
- [x] Unified 5-in-1 qutrit pipeline (`UnifiedQutritNet`): MNIST `82.20–82.60%`, Fashion `73.40–75.20%`, 3 seeds, <45s each, 954 params
- [ ] Improve live drawn `4` vs `9` generalization on `mnist_cluster` (stronger affine/stroke-width augmentation)
