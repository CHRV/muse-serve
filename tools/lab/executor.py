"""The executor behind every Modal entry of app.py: plain Python, no Modal import, so local tests can use it.

It lives in its own file (copied to /opt/lab/executor.py in the image) because app.py has to import Modal at module
level for its decorators. This process never imports sglang and never initialises CUDA: the snapshot of the container
must stay free of GPU state. The entry runs in a forked child (it inherits what was imported before the snapshot).
"""

import importlib
import io
import json
import multiprocessing
import os
import re
import runpy
import shutil
import signal
import sys
import tarfile
import time
import traceback
from pathlib import Path, PurePosixPath

import spec

PREIMPORT = ("torch", "numpy", "transformers", "safetensors", "aiohttp")  # safe without a GPU; never torch.cuda calls
VOLUMES = []  # Modal volumes (anything with commit() and reload()), set by app.py
LAST = {"bundle": None}  # the last bundle seen, used by stop_server() at container exit
TAIL_OUT, TAIL_ERR = 4000, 8000


def preimport(names=PREIMPORT):
    """Import heavy modules before the snapshot; a failure is reported, not raised."""
    out = {}
    for name in names:
        try:
            out[name] = str(getattr(importlib.import_module(name), "__version__", "ok"))  # plain str: the client has no torch
        except Exception as exc:  # noqa: BLE001
            out[name] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def refresh_volumes():
    """Best effort: see what other containers committed. Fails (and is ignored) while a server holds files open."""
    # /cache is a symlink to /__modal/volumes/<id>: SGLang's JIT resolves its staging sources through it and records
    # them as dependencies that vanish, so every run rebuilds. The resolved root keeps the staging under the build dir.
    jit = os.environ.get("SGLANG_JIT_CACHE_DIR")
    if jit and os.path.exists(jit):
        os.environ["SGLANG_JIT_CACHE_DIR"] = os.path.realpath(jit)
    for volume in VOLUMES:
        try:
            volume.reload()
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"[:200]
    return None


def commit_volumes():
    errors = []
    for volume in VOLUMES:
        try:
            volume.commit()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}"[:200])
    return errors


def unpack_bundle(bundle):
    """Unpack a tar.gz bundle to <work>/bundle/<sha256> (idempotent). Absolute paths, `..` and links are rejected."""
    sha = spec.sha(bundle)
    dest = spec.root("work") / "bundle" / sha
    if (dest / ".ok").exists():
        return dest
    tmp = dest.with_name(f"{sha}.{os.getpid()}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as tar:
        for member in tar.getmembers():
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"unsafe path in bundle: {member.name!r}")
            if member.isdir():
                (tmp / name).mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                (tmp / name).parent.mkdir(parents=True, exist_ok=True)
                (tmp / name).write_bytes(tar.extractfile(member).read())
            else:
                raise ValueError(f"unsupported member type in bundle: {member.name!r}")
    (tmp / ".ok").write_text(sha)
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    return dest


def write_call(task, files):
    """<work>/calls/<run_id>/{task.json, files/<name>}; the directory is recreated on every call."""
    run_id = re.sub(r"[^A-Za-z0-9._-]", "_", str(task.get("run_id") or "call"))
    call_dir = spec.root("work") / "calls" / run_id
    shutil.rmtree(call_dir, ignore_errors=True)
    (call_dir / "files").mkdir(parents=True)
    for name, data in files.items():
        if "/" in name or name in ("", ".", ".."):
            raise ValueError(f"unsafe file name: {name!r}")
        (call_dir / "files" / name).write_bytes(data)
    (call_dir / "task.json").write_text(json.dumps(task))
    return call_dir


def _child(entry, call_dir, bundle_dir):
    """Runs in the forked child: own session, output to files, then the entry as __main__."""
    code = 1
    try:
        os.setsid()
        os.chdir(call_dir)
        for fd, name in ((1, "stdout.log"), (2, "stderr.log")):
            os.dup2(os.open(call_dir / name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644), fd)
        sys.stdout, sys.stderr = open(1, "w", buffering=1, closefd=False), open(2, "w", buffering=1, closefd=False)  # noqa: SIM115
        sys.argv = [str(entry), str(call_dir)]
        sys.path.insert(0, str(bundle_dir))
        for name in [p.stem for p in Path(bundle_dir).iterdir() if p.suffix == ".py" or p.is_dir()]:
            sys.modules.pop(name, None)  # e.g. `spec`: the bundle's copy must win over the image's, inherited by the fork
        runpy.run_path(str(entry), run_name="__main__")
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
    finally:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # noqa: BLE001, S110
                pass
        os._exit(code)  # never run the parent's atexit handlers or threads' cleanup in a fork


def kill_group(pid):
    """SIGKILL the child's process group (it called setsid); never our own group."""
    try:
        if os.getpgid(pid) == pid:
            os.killpg(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_entry(bundle_dir, call_dir, limit):
    """Fork the child, wait `limit` seconds, kill its group on timeout. The server's session is not touched."""
    proc = multiprocessing.get_context("fork").Process(target=_child, args=(bundle_dir / "entry.py", call_dir, bundle_dir))
    start = time.monotonic()
    proc.start()
    proc.join(limit)
    timed_out = proc.is_alive()
    if timed_out:
        kill_group(proc.pid)
        proc.join(10)
    return {"returncode": proc.exitcode, "timed_out": timed_out, "seconds": round(time.monotonic() - start, 2)}


def read_tail(path, size):
    try:
        return Path(path).read_text(errors="replace")[-size:]
    except OSError:
        return ""


def execute(bundle, task, files):
    """Run bundle/entry.py for one task and return its result dict. Never raises."""
    start = time.monotonic()
    meta, result = {}, None
    try:
        LAST["bundle"] = bundle
        reload_error = refresh_volumes()
        bundle_dir = unpack_bundle(bundle)
        call_dir = write_call({**task, "bundle_sha": spec.sha(bundle)}, files)
        meta = run_entry(bundle_dir, call_dir, max(1, int(task.get("limit", 600))))
        meta.update(stdout_tail=read_tail(call_dir / "stdout.log", TAIL_OUT), stderr_tail=read_tail(call_dir / "stderr.log", TAIL_ERR))
        if reload_error:
            meta["reload_skipped"] = reload_error
        try:
            result = json.loads((call_dir / "result.json").read_text())
        except (OSError, ValueError):
            result = {"ok": False, "error": f"entry wrote no result.json (exit code {meta['returncode']})"}
        if meta["timed_out"]:
            result.update(ok=False, error=f"time limit of {task.get('limit')} s reached; the entry's process group was killed")
        elif meta["returncode"] != 0 and result.get("ok"):
            result.update(ok=False, error=f"entry exit code {meta['returncode']}")
    except Exception as exc:  # noqa: BLE001
        result = {"ok": False, "error": f"executor: {type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]}
    result.update(meta)
    errors = commit_volumes()
    if errors:
        result["commit_errors"] = errors
    result["total_seconds"] = round(time.monotonic() - start, 2)
    return result


def warm_gpu():
    """Before a GPU snapshot: libraries imported, a CUDA context, cuBLAS loaded. Never imports sglang (it is patched per call)."""
    out = preimport((*PREIMPORT, "triton", "cutlass", "sgl_kernel"))
    try:
        import torch

        torch.cuda.init()
        a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
        (a @ a).float().sum().item()  # loads cuBLAS
        torch.cuda.synchronize()
        out["cuda"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # noqa: BLE001
        out["cuda"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def execute_inproc(bundle, task, files):
    """Run bundle/entry.py for one task IN this process: no fork, because the process holds a CUDA context.

    For the GPU-snapshot class: the container is restored warm, serves one call and exits (scaledown 2 s), so the
    state a script leaves behind never reaches another call. The time limit is the Modal function timeout.
    """
    start = time.monotonic()
    try:
        reload_error = refresh_volumes()
        bundle_dir = unpack_bundle(bundle)
        call_dir = write_call({**task, "bundle_sha": spec.sha(bundle)}, files)
        sys.path.insert(0, str(bundle_dir))
        for name in [p.stem for p in Path(bundle_dir).iterdir() if p.suffix == ".py" or p.is_dir()]:
            sys.modules.pop(name, None)
        os.chdir(call_dir)
        saved_argv, sys.argv = sys.argv, [str(bundle_dir / "entry.py"), str(call_dir)]
        try:
            runpy.run_path(str(bundle_dir / "entry.py"), run_name="__main__")
        except SystemExit:
            pass
        finally:
            sys.argv = saved_argv
        result = json.loads((call_dir / "result.json").read_text())
        if reload_error:
            result["reload_skipped"] = reload_error
    except Exception as exc:  # noqa: BLE001
        result = {"ok": False, "error": f"executor: {type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]}
    errors = commit_volumes()
    if errors:
        result["commit_errors"] = errors
    result["total_seconds"] = round(time.monotonic() - start, 2)
    return result


def stop_server():
    """At container exit: ask the last bundle's entry to stop the server session (no-op when none was seen)."""
    if LAST["bundle"] is None:
        return {"ok": True, "skipped": "no bundle seen"}
    return execute(LAST["bundle"], {"op": "stop", "run_id": f"exit-{int(time.time())}", "limit": 120}, {})


def load_snap_job(key):
    """/data/snaps/<key>/{bundle.tgz, task.json, files/*} as (bundle, task, files); raises on a bad key or missing files."""
    if not re.fullmatch(r"[0-9a-f]{16}", key):
        raise ValueError(f"bad snapshot key {key!r}")
    base = spec.root("data") / "snaps" / key
    files_dir = base / "files"
    files = {p.name: p.read_bytes() for p in sorted(files_dir.glob("*"))} if files_dir.is_dir() else {}
    return (base / "bundle.tgz").read_bytes(), json.loads((base / "task.json").read_text()), files


def brief(result):
    """A small summary of a result, for snapshot hooks."""
    keys = ("ok", "error", "returncode", "timed_out", "seconds", "restarted")
    return {**{k: result[k] for k in keys if k in result}, "stderr_tail": result.get("stderr_tail", "")[-500:]}
