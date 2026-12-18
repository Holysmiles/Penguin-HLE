# Experiment Scripts

All reusable experiment, verification, and export scripts are organized by scope:

- `common/`: Cross-benchmark pipeline (`v3_pipeline.bash`), run summarization (`summarize_evobench_runs.py`), progress watcher (`watch_progress.py`), and RFC-0002 exporter (`export_rfc0002.py`).
- `evobench-hle/`: Launchers, preflight checks, and offline Docker smoke tests for Evo-Bench HLE (32/128).
- `hle-diamond-physics-text/`: Subset builder (`build_hle_diamond_physics_text.py`), preflight checker (`check_physics.py`), and launcher (`run_physics.sh`) for the HLE-Diamond text-only Physics subset (21/19).

Private configs (`config.local.json`, `config.physics-text.json`), benchmark tasks (`jobs/*/tasks/`), and raw experiment outputs (`jobs/*/runs/`) stay ignored under `/jobs/` and are never committed to Git.
