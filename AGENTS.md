# Agent Operating Rules — Iris-Image

> **Template Lineage:** Adapted from [North-Abyss/PT](https://github.com/North-Abyss/PT) (`v1.6.1`)
> **Read Order:** 1. [AGENTS.md](AGENTS.md) ──► 2. [agent-memory.md](agent-memory.md) ──► 3. [log.md](log.md) ──► 4. [docs/](docs/)

You are operating on **Iris-Image** (`Python · PyTorch · PennyLane · scikit-learn · Flask`).
Follow this operating contract strictly. Never assume; verify via commands.

---

## 1. Core Behavioral Anchors

1. **Investigate Before Editing:** Run `git status -s` and inspect target files before editing.
2. **Test & Verify:** Run the `unittest` suite (`PYTHONPATH=src /home/ksy/.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v`) plus `verify_scaling_tables.py` and `cross_verify_claims.py` before syncing.
3. **Append to `log.md`:** Document every session at the bottom of [log.md](log.md) with Goal, Changes, Why, and Verified results.
4. **Git Sync Protocol:** Stage, commit, and push public changes using `./gitsync.sh --sync -m "<type>: <description>"` (or `--skip-ci` for docs/UI-only commits). Keep `data/`, `.env`, `full-paper/`, `outputs/`, `models/`, and `tmp/` untracked/private where configured.
5. **Unified Python Environment:** Use `PYTHON_ENV` from `.env` (`/home/ksy/.venv`) rather than creating duplicate `.venv` directories.
6. **Honest Reporting:** Never overclaim or hand-transcribe numbers; cite exact measured outputs from CI CSVs and tests.
