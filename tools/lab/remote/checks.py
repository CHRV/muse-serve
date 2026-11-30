"""Checks of a patch: static rules (also used by the client, offline) and CPU checks in the judge image."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import spec
import tree

MAX_BYTES, MAX_LINE = 400_000, 400
FORBIDDEN = "python/sglang/srt/model_loader/"
PROBE = """
import importlib, importlib.metadata as md, json, sys
out = {"imports": {}, "plugins": [], "versions": {}}
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
        out["imports"][name] = "ok"
    except Exception as exc:  # report every module, whatever it raises
        out["imports"][name] = f"{type(exc).__name__}: {exc}"[:300]
out["plugins"] = sorted(f"{e.name} = {e.value}" for e in md.entry_points(group="sglang.srt.plugins"))
for dist in ("torch", "nvidia-cutlass-dsl", "cutlass", "triton", "sglang", "sgl-kernel"):
    try:
        out["versions"][dist] = md.version(dist)
    except md.PackageNotFoundError:
        out["versions"][dist] = None
print(json.dumps(out))
"""


def static_problems(diff):
    """Offline rules of RULES.md; returns a list of problems (empty = fine)."""
    problems = []
    if len(diff) > MAX_BYTES:
        problems.append(f"patch is {len(diff)} bytes, the limit is {MAX_BYTES}")
    text = diff.decode("utf-8", errors="replace")
    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith("+") and not line.startswith("+++") and len(line) - 1 > MAX_LINE:
            problems.append(f"line {number}: added line of {len(line) - 1} characters (limit {MAX_LINE})")
    if "GIT binary patch" in text or "\nBinary files " in text:
        problems.append("binary change")
    if "\nrename from " in text or "\nrename to " in text:
        problems.append("rename")
    paths = tree.touched_paths(text)
    if not paths:
        problems.append("no file path found in the diff")
    for path in paths:
        if path.startswith(FORBIDDEN):
            problems.append(f"{path}: model_loader is off limits")
        elif not path.startswith("python/sglang/"):
            problems.append(f"{path}: only paths under python/sglang/ are allowed")
    return problems


def compile_files(base, paths):
    """Syntax-check the .py files among `paths` (relative to `base`); returns problems."""
    problems = []
    for rel in paths:
        path = Path(base) / rel
        if path.suffix == ".py" and path.exists():
            try:
                compile(path.read_text(), str(path), "exec")
            except (SyntaxError, ValueError) as exc:
                problems.append(f"{rel}: {type(exc).__name__}: {exc}")
    return problems


def scratch_apply(diff, stock_python):
    """Apply the diff to copies of the touched stock files only; returns (touched paths, problems)."""
    text = diff.decode()
    touched = tree.touched_paths(text)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp) / "tree"
        for rel in touched:
            source = Path(stock_python).parent / rel
            if source.is_file():
                (scratch / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, scratch / rel)
        scratch.mkdir(parents=True, exist_ok=True)
        (Path(tmp) / "patch.diff").write_bytes(diff)
        try:
            tree.apply_diff(Path(tmp) / "patch.diff", scratch)
        except RuntimeError as exc:
            return touched, [str(exc)]
        return touched, compile_files(scratch, touched)


def module_names(paths):
    names = []
    for rel in paths:
        if rel.startswith("python/") and rel.endswith(".py"):
            parts = rel[len("python/") : -3].split("/")
            names.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return names


def probe(python_dir, pythonpath, modules):
    """Import modules and list plugins/versions in a fresh interpreter whose path starts at the tree."""
    env = {**os.environ, "PYTHONPATH": ":".join([str(python_dir), *pythonpath])}
    done = subprocess.run(
        [sys.executable, "-c", PROBE, *modules], env=env, capture_output=True, text=True, timeout=600, check=False
    )
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {"error": f"probe failed (exit {done.returncode}): {done.stderr[-1500:]}"}


def run(task, files_dir):
    """op `check`: apply the patch, compile, import what can import on CPU, find the plugin, report versions."""
    result = {"ok": False, "stock_hash": tree.stock_hash()}
    patch = Path(files_dir) / "patch.diff"
    if patch.exists():
        diff = patch.read_bytes()
        result["static_problems"] = static_problems(diff)
        python_dir = tree.build(task["patch_sha"], files_dir)
        touched = tree.touched_paths(diff.decode())
        result["compile_problems"] = compile_files(python_dir.parent, touched)
        modules = module_names(touched)
    else:
        python_dir, modules = spec.root("stock"), []
    pythonpath = []
    try:
        from sim import config

        pythonpath = config.launch_overrides(task["server"], spec.root("data") / "models" / "target").get("pythonpath", [])
    except ImportError as exc:
        result["sim_error"] = f"sim.config not importable: {exc}"
    result["probe"] = probe(python_dir, pythonpath, modules)
    imports = result["probe"].get("imports", {})
    result["import_failures"] = {name: why for name, why in imports.items() if why != "ok"}  # informative: CPU container
    result["plugin_found"] = bool(pythonpath) and bool(result["probe"].get("plugins"))  # entry points from the sim path
    result["ok"] = not result.get("static_problems") and not result.get("compile_problems") and result["plugin_found"]
    return result
