"""One-time installer for automatic ASSUME diagnostics (run in repo root).

Keep this file, matd3.py and diagnostics.py together. No environment variable,
extra command or manual path assignment is needed for subsequent simulations.
"""

import argparse
import ast
import hashlib
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


IMPORT = "from assume.reinforcement_learning.algorithms.diagnostics import diagnostics_run as _thesis_diagnostics_run"
DECORATOR = "@_thesis_diagnostics_run"


def normalized_hash(text):
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


# Exact source fingerprints of the diagnostic-enabled files previously supplied.
# If a user edited their training algorithm separately, do not silently replace it.
KNOWN_OLD_MATD3 = "b6437544206ce1429b72d798c0dff9dd3115a48d6e2d9a5dc855147758acdb67"
KNOWN_OLD_DIAGNOSTICS = "a301e2426847a4cb4f93077142a7de4c93b0f51e966de63a778ab4a37d146d98"


def read(p):
    return p.read_text(encoding="utf-8-sig")


def patched_loader(source):
    tree = ast.parse(source)
    matches = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name == "run_learning"]
    if len(matches) != 1:
        raise ValueError("Expected exactly one top-level synchronous run_learning function.")
    func = matches[0]
    args = func.args.posonlyargs + func.args.args
    if not args or args[0].arg != "world":
        raise ValueError("run_learning does not match the expected ASSUME world signature.")
    if any(isinstance(d, ast.Name) and d.id == "_thesis_diagnostics_run"
           for d in func.decorator_list):
        if IMPORT not in source:
            raise ValueError("Existing diagnostics decorator has no expected import.")
        return source
    # Insert import and outer decorator before existing decorators, preserving body.
    first_line = min([func.lineno] + [d.lineno for d in func.decorator_list])
    lines = source.splitlines(keepends=True)
    lines[first_line - 1:first_line - 1] = [IMPORT + "\n", DECORATOR + "\n"]
    updated = "".join(lines)
    compile(updated, "loader_csv.py", "exec")
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="ASSUME repository root")
    parser.add_argument("--force", action="store_true", help="Replace locally modified algorithm files after backing them up (review changes first).")
    args = parser.parse_args()
    root = args.repo.resolve()
    source_dir = Path(__file__).resolve().parent
    algo = root / "assume" / "reinforcement_learning" / "algorithms"
    loader = root / "assume" / "scenario" / "loader_csv.py"
    if not (algo / "matd3.py").is_file() or not loader.is_file():
        raise SystemExit("Not an ASSUME repository root. Start the script from your ASSUME folder.")
    changes = {}
    for name, old_hash in [("matd3.py", KNOWN_OLD_MATD3),
                           ("diagnostics.py", KNOWN_OLD_DIAGNOSTICS)]:
        original = algo / name
        incoming = source_dir / name
        if not incoming.is_file():
            raise SystemExit(f"Missing {name} next to this installer.")
        new = read(incoming)
        compile(new, name, "exec")
        current = read(original) if original.exists() else None
        if current == new:
            continue
        if current is not None and normalized_hash(current) != old_hash and not args.force:
            raise SystemExit(f"{original} differs from the previously supplied diagnostic version. "
                             "No changes made. Review local changes first; --force is only for "
                             "an authorized replacement with backup.")
        changes[original] = new
    current_loader = read(loader)
    new_loader = patched_loader(current_loader)
    if new_loader != current_loader:
        changes[loader] = new_loader
    if not changes:
        print("Automatic diagnostics already installed. No changes made.")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    backup = root / "thesis" / "diagnostics_install_backups" / stamp
    backup.mkdir(parents=True, exist_ok=False)
    # Back up before any file is changed; newly introduced files have no backup.
    for path in changes:
        if path.exists():
            target = backup / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    # Stage and syntax-check every file before replacing live copies.
    staged = {}
    try:
        for path, content in changes.items():
            temp = path.with_name(path.name + ".diagnostics-install.tmp")
            if temp.exists():
                raise FileExistsError(temp)
            temp.write_text(content, encoding="utf-8", newline="\n")
            staged[path] = temp
        applied = []
        try:
            for path, temp in staged.items():
                temp.replace(path)
                applied.append(path)
        except Exception:
            for path in reversed(applied):
                saved = backup / path.relative_to(root)
                if saved.is_file():
                    shutil.copy2(saved, path)
                else:
                    path.unlink()
            raise
    finally:
        for temp in staged.values():
            if temp.exists():
                temp.unlink()
    print("Automatic diagnostics installed successfully:")
    for path in changes:
        print("  " + str(path.relative_to(root)))
    print("Backup:", backup)
    print("Start simulations normally. No environment variable is needed.")
    print("Output: thesis/results/<simulation_id>/diagnostics/<run_id>/diagnostics.jsonl")


if __name__ == "__main__":
    main()
