# Reproducible thesis experiments

`run_experiments.py` runs the six ASSUME implementations over `example_02a`
and `example_02b`, with seeds 1 through 5. It uses one detached Git worktree
and one Python process per run. Each run uses the existing PostgreSQL database,
its own CSV export directory, diagnostics session, log, and manifest row.

## Commands

Run the read-only plan first:

```powershell
python thesis/run_experiments.py --dry-run
```

Start a fresh matrix with a backup and the existing simulation IDs:

```powershell
python thesis/run_experiments.py --restart --all
```

The runner is sequential. It continues after a failed run and records the
error in `thesis/experiment_runs/experiment_manifest.csv`. Resume skips runs
whose status is `completed`.

Mutating commands acquire `thesis/experiment_runs/runner.lock`. A second
runner exits immediately while the lock is held, so manually starting
`--all --resume` cannot create concurrent database writers.

The recorded duration is wall-clock time. A Windows sleep or hibernation can
therefore inflate it. Training data and episode counts remain valid, while
wall-clock efficiency comparisons should exclude interrupted runs.

Inspect status, run one subset, or retry failures:

```powershell
python thesis/run_experiments.py --status
python thesis/run_experiments.py --scenario 02a --cases C3 C4 --seeds 1 2 3 4 5 --resume
python thesis/run_experiments.py --retry-failed --resume
```

The generated raw tables and derived per-run exports are placed in
Before each run, rows for exactly that simulation ID are deleted from
PostgreSQL after the backup, so Grafana sees only the current run. The
generated raw tables and derived per-run exports are placed in
`thesis/figures/<simulation_id>`. Diagnostics are in
`thesis/results/<simulation_id>/diagnostics`. A dated backup of targeted old
generated outputs is created before a new manifest is initialized.
