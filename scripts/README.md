# Iris-Image Scripts Reference

Mirrors the clean `../PT` layout: `scripts/dev/` for local development and audit utilities, `scripts/deployment/` for release automation, `tests/` for unittest files only, and `tmp/archive/` for one-off local-only scripts and submission material.

```text
scripts/
├── dev/                        # Development, benchmark & audit utilities
│   ├── build_scaling_report.py #   Merge CI scaling cells into Markdown/CSV
│   ├── cross_verify_claims.py  #   Verify docs/paper/anchor/demo against CI CSV
│   ├── export_paper_figures.py #   Export paper figures (local-only)
│   ├── generate_graphs.py      #   Post-run training graphs (called by run.sh)
│   ├── generate_pipeline_visuals.py
│   ├── generate_presentation_graphs.py
│   ├── prepare_demo_checkpoint.py
│   ├── train_simple_cluster.py    #   2-qutrit 3x3 patch cluster trainer (>=60% gate)
│   ├── train_unified_cluster.py   #   5-in-1 unified qutrit pipeline trainer (3 seeds)
│   └── verify_scaling_tables.py
└── README.md                   # This manual
```

Usage:

```bash
PYTHONPATH=src /home/ksy/.venv/bin/python scripts/dev/generate_graphs.py --run-dir models/latest
/home/ksy/.venv/bin/python scripts/dev/verify_scaling_tables.py
/home/ksy/.venv/bin/python scripts/dev/cross_verify_claims.py
```
