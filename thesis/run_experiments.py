"""Run the reproducible ASSUME thesis experiment matrix.

The runner uses detached Git worktrees and one child Python process per run.
It never changes the caller's checkout.  Use ``--dry-run`` before ``--all``.
"""

from __future__ import annotations

import argparse
import atexit
import csv
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "examples" / "inputs"
RUN_ROOT = ROOT / "thesis" / "experiment_runs"
MANIFEST = RUN_ROOT / "experiment_manifest.csv"
BACKUP_ROOT = RUN_ROOT / "backups"
LOG_ROOT = RUN_ROOT / "logs"
DATABASE_URI = "postgresql://assume:assume@localhost:5432/assume"
RAW_ROOT = ROOT / "thesis" / "raw_exports"
FIGURES_ROOT = ROOT / "thesis" / "figures"
RESULTS_ROOT = ROOT / "thesis" / "results"
WORK_ROOT = RUN_ROOT / "worktrees"
LOCK_PATH = RUN_ROOT / "runner.lock"

CASES = {
    "C1": ("baseline-logging", "c1"),
    "C2": ("layer_normalization", "c2"),
    "C2_ONLY_ACTOR": ("ln_only_actor", "c2_only_actor"),
    "C2_ONLY_CRITIC": ("ln_only_critic", "c2_only_critic"),
    "C3": ("pink_noise", "c3"),
    "C4": ("parameter_space_noise", "c4"),
}
SCENARIOS = ("02a", "02b")
SEEDS = (1, 2, 3, 4, 5)
FIELDS = (
    "series",
    "branch",
    "commit",
    "scenario",
    "case",
    "seed",
    "simulation_id",
    "status",
    "attempts",
    "start_utc",
    "end_utc",
    "duration_seconds",
    "training_duration_seconds",
    "episodes_completed",
    "device",
    "python_version",
    "torch_version",
    "cpu",
    "gpu",
    "worktree",
    "csv_path",
    "diagnostics_path",
    "database_path",
    "log_path",
    "error",
)


def now() -> datetime:
    return datetime.now(timezone.utc)


def stamp(value: datetime | None) -> str:
    return value.isoformat() if value else ""


def git(*args: str, cwd: Path = ROOT) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, text=True, capture_output=True, check=True
    )
    return result.stdout.strip()


def simulation_id(scenario: str, code: str, seed: int) -> str:
    return f"example_{scenario}_{code}_seed_{seed:02d}"


def planned_rows(series: str) -> list[dict[str, str]]:
    rows = []
    for scenario in SCENARIOS:
        for case, (branch, code) in CASES.items():
            for seed in SEEDS:
                rows.append(
                    {
                        "series": series,
                        "branch": branch,
                        "commit": "",
                        "scenario": scenario,
                        "case": case,
                        "seed": str(seed),
                        "simulation_id": simulation_id(scenario, code, seed),
                        "status": "pending",
                        "attempts": "0",
                        **{field: "" for field in FIELDS if field not in {
                            "series", "branch", "scenario", "case", "seed",
                            "simulation_id", "status", "attempts"
                        }},
                    }
                )
    return rows


def read_manifest() -> list[dict[str, str]]:
    if not MANIFEST.exists():
        return []
    with MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_manifest(rows: list[dict[str, str]]) -> None:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    temporary = MANIFEST.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(MANIFEST)


class RunnerLock:
    """Prevent two mutating experiment runners from using one manifest/database."""

    def __init__(self, path: Path = LOCK_PATH):
        self.path = path
        self.handle = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+", encoding="utf-8")
        self.handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                self.handle.close()
                self.handle = None
                raise RuntimeError(
                    f"another experiment runner already holds {self.path}"
                ) from exc
        else:
            import fcntl
            try:
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                self.handle.close()
                self.handle = None
                raise RuntimeError(
                    f"another experiment runner already holds {self.path}"
                ) from exc
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.write(json.dumps({"pid": os.getpid(), "started_utc": stamp(now())}))
        self.handle.flush()

    def release(self) -> None:
        if self.handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close()
            self.handle = None


def validate_branches() -> dict[str, str]:
    commits = {}
    for case, (branch, _) in CASES.items():
        local = git("rev-parse", f"refs/heads/{branch}")
        remote = git("ls-remote", "--heads", "origin", branch).split()[0]
        if local != remote:
            raise RuntimeError(f"{branch} is not synchronized with origin")
        commits[case] = local
        for path in (
            "assume/reinforcement_learning/algorithms/diagnostics.py",
            "assume/reinforcement_learning/algorithms/matd3.py",
            "assume/scenario/loader_csv.py",
        ):
            git("cat-file", "-e", f"{branch}:{path}")
        loader = git("show", f"{branch}:assume/scenario/loader_csv.py")
        matd3 = git("show", f"{branch}:assume/reinforcement_learning/algorithms/matd3.py")
        if "diagnostics_run" not in loader or "get_diagnostics_session" not in matd3:
            raise RuntimeError(f"diagnostics are not active on {branch}")
        if case == "C3":
            role = git("show", f"{branch}:assume/reinforcement_learning/learning_role.py")
            utils = git("show", f"{branch}:assume/reinforcement_learning/learning_utils.py")
            if "initialize_pink_noise" not in role or "PinkNoiseSequence" not in utils:
                raise RuntimeError("pink_noise branch does not contain active Pink Noise")
        if case == "C4":
            role = git("show", f"{branch}:assume/reinforcement_learning/learning_role.py")
            noise = git("show", f"{branch}:assume/reinforcement_learning/parameter_noise.py")
            if "parameter_noise_stddev" not in role or "adapt_parameter_noise" not in noise:
                raise RuntimeError("parameter_space_noise branch does not contain active parameter noise")
    return commits


def make_backup_and_clean() -> Path:
    targets: list[Path] = []
    prefixes = tuple(
        f"example_{scenario}_{code}_seed_"
        for scenario in SCENARIOS
        for _, code in CASES.values()
    )
    for root in (RESULTS_ROOT, FIGURES_ROOT, RAW_ROOT, ROOT / "tensorboard", ROOT / "learned_strategies"):
        if root.exists():
            targets.extend(
                path for path in root.iterdir()
                if path.is_dir() and path.name.startswith(prefixes)
            )
    backup = BACKUP_ROOT / now().strftime("%Y%m%dT%H%M%SZ")
    backup.mkdir(parents=True, exist_ok=False)
    for target in targets:
        destination = backup / target.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(target, destination)
    for target in targets:
        shutil.rmtree(target)
    backup_postgres_results(backup)
    return backup


def backup_postgres_results(backup: Path) -> None:
    """Export existing rows for the 60 target IDs before ASSUME overwrites them."""
    import pandas as pd
    from sqlalchemy import create_engine, inspect, text

    ids = [
        simulation_id(scenario, code, seed)
        for scenario in SCENARIOS
        for _, code in CASES.values()
        for seed in SEEDS
    ]
    engine = create_engine(DATABASE_URI, connect_args={"connect_timeout": 5})
    destination = backup / "postgresql"
    destination.mkdir(parents=True, exist_ok=True)
    try:
        inspector = inspect(engine)
        for table in inspector.get_table_names():
            columns = {column["name"] for column in inspector.get_columns(table)}
            if "simulation" not in columns:
                continue
            data = pd.read_sql_query(
                text(f'SELECT * FROM "{table}" WHERE simulation = ANY(:ids)'),
                engine,
                params={"ids": ids},
            )
            if not data.empty:
                data.to_csv(destination / f"{table}.csv", index=False)
    finally:
        engine.dispose()


def clear_postgres_simulation(simulation: str) -> None:
    """Remove only one simulation ID from every PostgreSQL table before rerun."""
    from sqlalchemy import create_engine, inspect, text

    engine = create_engine(DATABASE_URI, connect_args={"connect_timeout": 5})
    try:
        inspector = inspect(engine)
        with engine.begin() as connection:
            for table in inspector.get_table_names():
                columns = {column["name"] for column in inspector.get_columns(table)}
                if "simulation" in columns and table != "spatial_ref_sys":
                    connection.execute(
                        text(f'DELETE FROM "{table}" WHERE simulation = :simulation'),
                        {"simulation": simulation},
                    )
    finally:
        engine.dispose()


def create_config(worktree: Path, row: dict[str, str], temp_root: Path) -> Path:
    scenario = row["scenario"]
    source = worktree / "examples" / "inputs" / f"example_{scenario}"
    destination = temp_root / f"example_{scenario}"
    shutil.copytree(source, destination)
    config_path = destination / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    case = config["base"]
    case["simulation_id"] = row["simulation_id"]
    case["seed"] = int(row["seed"])
    if case.get("learning_config", {}).get("continue_learning", False):
        raise RuntimeError("continue_learning must be false for reproducible experiments")
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return destination


def child_code() -> str:
    return r'''
import json, os, sys, time
from pathlib import Path
from assume import World
from assume.scenario.loader_csv import load_scenario_folder, run_learning

scenario, input_path, db_uri, csv_path = sys.argv[1:5]
start = time.perf_counter()
world = World(database_uri=db_uri, export_csv_path=csv_path, log_level="INFO")
load_scenario_folder(world, inputs_path=input_path, scenario=f"example_{scenario}", study_case="base")
if world.learning_mode:
    run_learning(world)
world.run()
print(json.dumps({"training_duration_seconds": time.perf_counter() - start,
                  "simulation_id": world.scenario_data.get("simulation_id"),
                  "device": str(world.learning_role.device) if world.learning_role else ""}))
'''


def copy_tree(source: Path, destination: Path) -> None:
    if not source.exists():
        return
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)


def run_one(row: dict[str, str], commits: dict[str, str], worktree: Path) -> dict[str, str]:
    sim = row["simulation_id"]
    log_path = LOG_ROOT / f"{sim}.log"
    csv_path = RAW_ROOT / sim
    central_result = RESULTS_ROOT / sim
    central_figure = FIGURES_ROOT / sim
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    for path in (central_result, central_figure):
        if path.exists():
            shutil.rmtree(path)
    temp_root = Path(tempfile.mkdtemp(prefix=f"assume-{sim}-"))
    started = now()
    row.update(commit=commits[row["case"]], status="running", start_utc=stamp(started), attempts=str(int(row["attempts"]) + 1), worktree=str(worktree), database_path="postgresql://localhost:5432/assume", log_path=str(log_path))
    try:
        clear_postgres_simulation(sim)
        input_path = create_config(worktree, row, temp_root)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(worktree)
        env.setdefault("PYTHONHASHSEED", row["seed"])
        command = [sys.executable, "-c", child_code(), row["scenario"], str(temp_root), DATABASE_URI, str(RAW_ROOT)]
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=worktree, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
        if result.returncode:
            raise RuntimeError(f"simulation process exited with code {result.returncode}")
        child_info = {}
        for line in reversed(log_path.read_text(encoding="utf-8", errors="replace").splitlines()):
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict) and "training_duration_seconds" in candidate:
                child_info = candidate
                break
        result_dir = worktree / "thesis" / "results" / sim
        if not result_dir.is_dir() or not list(result_dir.glob("diagnostics/*/metadata.json")):
            raise RuntimeError("simulation completed without expected diagnostics metadata")
        copy_tree(result_dir, central_result)
        row["diagnostics_path"] = str(central_result / "diagnostics")
        row["csv_path"] = str(csv_path)
        postprocess_run(sim, central_figure)
        row["status"] = "completed"
        row["training_duration_seconds"] = str(child_info.get("training_duration_seconds", ""))
        row["device"] = str(child_info.get("device", ""))
        row["python_version"] = platform.python_version()
        row["cpu"] = platform.processor()
        row["gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        timing_path = central_result / "timing.json"
        if timing_path.exists():
            timing = json.loads(timing_path.read_text(encoding="utf-8"))
            row["episodes_completed"] = str(timing.get("training_episodes_completed", ""))
    except Exception as exc:
        row["status"] = "failed"
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        ended = now()
        row["end_utc"] = stamp(ended)
        row["duration_seconds"] = f"{(ended - started).total_seconds():.3f}"
        shutil.rmtree(temp_root, ignore_errors=True)
    return row


def postprocess_run(simulation: str, output: Path) -> None:
    """Create the existing per-run thesis CSV/plot exports from the isolated DB."""
    import importlib.util
    import pandas as pd
    from sqlalchemy import create_engine, text

    module_spec = importlib.util.spec_from_file_location(
        "assume_thesis_plot_results", ROOT / "thesis" / "plot_results.py"
    )
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError("could not load thesis/plot_results.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    module.simulation = simulation
    module.initial_episodes = 5
    module.final_policy_verified = False
    module.show_figures = False
    module.save_figures = True
    engine = create_engine(DATABASE_URI, connect_args={"connect_timeout": 5})
    try:
        def query(table: str) -> pd.DataFrame:
            try:
                return pd.read_sql_query(
                    text(f"SELECT * FROM {table} WHERE simulation = :simulation"),
                    engine,
                    params={"simulation": simulation},
                )
            except Exception:
                return pd.DataFrame()
        timing_path = RESULTS_ROOT / simulation / "timing.json"
        timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else None
        module.analyze(
            query("rl_params"), query("rl_grad_params"), query("rl_meta"),
            query("market_orders"), query("market_meta"), output, timing=timing
        )
    finally:
        engine.dispose()


def run_comparisons() -> None:
    """Run the existing aggregate comparisons after the complete matrix finishes."""
    for scenario in ("02a", "02b"):
        for comparison in ("all", "ln-placement"):
            command = [
                sys.executable,
                str(ROOT / "thesis" / "compare_runs.py"),
                "--scenario", scenario,
                "--comparison", comparison,
                "--diagnostics",
                "--no-show",
            ]
            log_path = LOG_ROOT / f"compare_{scenario}_{comparison}.log"
            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
            if result.returncode:
                raise RuntimeError(f"compare_runs failed for {scenario}/{comparison}")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--restart", action="store_true", help="backup outputs and initialize all 60 IDs again")
    p.add_argument("--scenario", choices=SCENARIOS)
    p.add_argument("--cases", nargs="+", choices=tuple(CASES))
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    p.add_argument("--status", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    return p


def main() -> int:
    args = parser().parse_args()
    if args.status:
        rows = read_manifest()
        counts = {}
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        print(json.dumps(counts, indent=2))
        return 0
    if not any((args.dry_run, args.all, args.retry_failed, args.scenario)):
        parser().error("choose --dry-run, --all, --scenario, --retry-failed, or --status")
    commits = validate_branches()
    if args.dry_run:
        rows = planned_rows("dry-run")
        if args.scenario:
            rows = [r for r in rows if r["scenario"] == args.scenario]
        if args.cases:
            rows = [r for r in rows if r["case"] in args.cases]
        if args.seeds:
            rows = [r for r in rows if int(r["seed"]) in args.seeds]
        print(f"planned_runs={len(rows)}")
        for row in rows:
            print(f"{row['case']:16} {row['branch']:24} {row['scenario']} seed={row['seed']} {row['simulation_id']}")
        return 0
    runner_lock = RunnerLock()
    runner_lock.acquire()
    atexit.register(runner_lock.release)
    rows = read_manifest()
    if not rows or args.restart:
        series = now().strftime("%Y%m%dT%H%M%SZ")
        backup = make_backup_and_clean()
        print(f"backup={backup}")
        rows = planned_rows(series)
        write_manifest(rows)
    elif not args.resume and args.all:
        raise SystemExit("manifest already exists; use --all --resume to continue")
    selected = rows
    if args.scenario:
        selected = [r for r in selected if r["scenario"] == args.scenario]
    if args.cases:
        selected = [r for r in selected if r["case"] in args.cases]
    if args.seeds:
        selected = [r for r in selected if int(r["seed"]) in args.seeds]
    if args.retry_failed:
        selected = [r for r in selected if r["status"] in {"failed", "interrupted"}]
    elif args.resume or args.all:
        selected = [r for r in selected if r["status"] != "completed"]
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    for row in selected:
        branch = row["branch"]
        worktree = WORK_ROOT / branch
        if not worktree.exists():
            git("worktree", "add", "--detach", str(worktree), branch)
        print(f"RUN {row['simulation_id']} ({row['case']} {row['scenario']} seed {row['seed']})", flush=True)
        row["commit"] = commits[row["case"]]
        row["status"] = "running"
        write_manifest(rows)
        run_one(row, commits, worktree)
        write_manifest(rows)
        print(f"{row['status'].upper()} {row['simulation_id']}", flush=True)
    if rows and all(row["status"] == "completed" for row in rows):
        run_comparisons()
    return 0 if all(r["status"] == "completed" for r in rows if r in selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
