"""Stock tree + diff -> patched tree. Standard library only (the client uses touched_paths and apply_diff too).

The patched tree is a real copy of the stock tree (91 MB), not hard links: a profiler that patches the tree in
place (profile.pre_launch for `step`) must never be able to reach the stock files.
"""

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import spec

IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")
DIFF_FILE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.MULTILINE)


def touched_paths(diff_text):
    """Paths (relative to the SGLang repo root, e.g. python/sglang/...) that a diff creates, edits or deletes."""
    paths = set()
    for old, new in DIFF_FILE.findall(diff_text):
        paths.update((old, new))
    for line in diff_text.splitlines():
        if line.startswith(("--- a/", "+++ b/")):
            paths.add(line[6:].split("\t")[0])
    return sorted(paths)


def apply_diff(diff_path, base):
    """Apply a diff with `-p1` inside `base` (its paths start at the repo root). `patch` first, `git apply` second."""
    attempts = (
        ["patch", "-p1", "-s", "--no-backup-if-mismatch", "-d", str(base), "-i", str(diff_path)],
        ["git", "apply", "-p1", str(diff_path)],  # fallback; assumes `base` is outside any git work tree
    )
    errors = []
    for cmd in attempts:
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=str(base))
        except FileNotFoundError:
            errors.append(f"{cmd[0]}: not installed")
            continue
        if done.returncode == 0:
            return
        errors.append(f"{cmd[0]}: {(done.stdout + done.stderr).strip()[-1500:]}")
    raise RuntimeError("the diff does not apply to the stock tree: " + " | ".join(errors))


def manifest_hash(python_dir):
    """Hash of the names and contents of every file of a tree (cached per process by the caller)."""
    digest = hashlib.sha256()
    python_dir = Path(python_dir)
    for path in sorted(p for p in python_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(path.relative_to(python_dir).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def stock_hash():
    """Manifest hash of the stock tree, computed once per container and kept in the work directory."""
    cached = spec.root("work") / "stock_manifest.txt"
    if cached.exists():
        return cached.read_text().strip()
    value = manifest_hash(spec.root("stock"))
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(value)
    return value


def build(patch_sha, files_dir, variant=""):
    """Directory to put on PYTHONPATH for this patch (the stock tree itself for the stock patch).

    A non-empty `variant` always returns a fresh private copy (stock included), for a profiler that edits the tree.
    """
    if patch_sha == spec.STOCK and not variant:
        return spec.root("stock")
    dest = spec.root("work") / "tree" / (f"{patch_sha}.{variant}" if variant else patch_sha)
    marker, python_dir = dest / ".ok", dest / "python"
    if marker.exists() and not variant:
        return python_dir
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(spec.root("stock"), python_dir, ignore=IGNORE)
    touched = []
    if patch_sha != spec.STOCK:
        patch = Path(files_dir) / "patch.diff"
        data = patch.read_bytes()
        if spec.sha(data) != patch_sha:
            raise ValueError("patch.diff does not match the task's patch_sha")
        apply_diff(patch, dest)
        touched = touched_paths(data.decode())
    marker.write_text(json.dumps({"patch_sha": patch_sha, "touched": touched}))
    return python_dir
