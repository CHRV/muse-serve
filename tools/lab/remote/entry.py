"""python entry.py <call_dir>: read task.json, dispatch its op, write result.json (always, also on an exception)."""

import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import server
import spec
import tree

STARTUP = re.compile(r"Engine startup timings \(s\): (.*)")
MEMORY = re.compile(r"mem usage=|avail mem=|KV [Cc]ache|Post-capture KV|HiCache memory|Load weight end")


def parse_startup(log):
    """The `Engine startup timings (s): ...` line of a server log as {name: seconds, cuda_graph: {...}}."""
    with open(log, errors="replace") as lines:
        for line in lines:
            found = STARTUP.search(line)
            if found:
                body = found.group(1)
                graph = re.search(r"cuda_graph=\{([^}]*)\}", body)
                out = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", re.sub(r"cuda_graph=\{[^}]*\}", "", body))}
                if graph:
                    out["cuda_graph"] = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", graph.group(1))}
                return out
    return {}


def memory_lines(log, limit=40):
    """Rank 0's memory lines from a server log (weights, graph capture, KV sizing), shortened."""
    out = []
    with open(log, errors="replace") as lines:
        for line in lines:
            if "TP0" in line and MEMORY.search(line) and len(out) < limit:
                out.append(line.strip()[:300])
    return out


def write_json(path, obj):
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def run_group(cmd, env, timeout, log):
    """Run a command in its own session with a time limit; the whole group is killed on timeout."""
    with open(log, "wb") as out:
        proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return proc.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return proc.returncode, True


def start_server(task, files_dir, patch_sha, variant="", profiles=()):
    """A ready server for one patch: returns (session, pre). A live session with the same key is reused as it is."""
    sub = {**task, "patch_sha": patch_sha}
    live = server.reusable(sub)
    if live:
        return {**live, "reused": True}, server.NO_PRE
    tree_dir = tree.build(patch_sha, files_dir, variant)
    pre = server.NO_PRE
    if profiles:
        import profilers

        pre = profilers.pre_launch(list(profiles), tree_dir, files_dir, spec.root("data") / "runs" / task["run_id"])
    session = server.ensure(sub, files_dir, tree_dir, pre)
    session["warm_ok"] = server.warm(session)
    return session, pre


def measure(task, session, out_dir, profiles):
    """Load generation against a ready server, with the profilers around it."""
    import loadgen
    import profilers

    out_dir.mkdir(parents=True, exist_ok=True)
    target = spec.root("data") / "models" / "target"
    handle = profilers.start(list(profiles), session, out_dir) if profiles else None
    try:
        load = loadgen.run(f"http://127.0.0.1:{session['port']}", task["workload"], target if target.exists() else None, out_dir)
    finally:
        profile = profilers.stop(handle) if handle is not None else None
    return load, profile


def slim(load):
    """A loadgen result without the per-request token lists (the full file stays in the artifacts)."""
    if not load:
        return None
    return {**load, "loads": [{k: v for k, v in item.items() if k != "requests"} for item in load.get("loads", [])]}


def stock_baseline(task, files_dir, run_dir, result):
    key = spec.stock_result_key(spec.ServerSpec(**task["server"]), spec.WorkloadSpec(**task["workload"]))
    cache = spec.root("data") / "runs" / "stock" / f"{key}.json"
    if task["baseline"] == "cached" and cache.exists():
        result["stock_source"] = f"cache {key}"
        return json.loads(cache.read_text())
    session, _ = start_server(task, files_dir, spec.STOCK)
    try:
        load, _ = measure({**task, "patch_sha": spec.STOCK}, session, run_dir / "stock", ())
        result["stock_startup"] = parse_startup(session["log"])
    finally:
        server.stop()
    cache.parent.mkdir(parents=True, exist_ok=True)
    write_json(cache, load)
    result["stock_source"] = f"fresh {key}"
    return load


def op_run(task, call_dir):
    files_dir, patch_sha = call_dir / "files", task["patch_sha"]
    run_dir = spec.root("data") / "runs" / task["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {"ok": True, "run_id": task["run_id"], "patch_sha": patch_sha, "stock_hash": tree.stock_hash(), "warnings": []}
    stock = stock_baseline(task, files_dir, run_dir, result) if task["baseline"] != "none" and patch_sha != spec.STOCK else None
    profiles = [p for p in task["profile"] if p != "timing"]
    session = None
    try:
        variant = "prof" if "step" in profiles else ""
        session, _ = start_server(task, files_dir, patch_sha, variant, profiles)
        if session["reused"] and {"step", "nsys"} & set(profiles):
            result["warnings"].append("server session reused: launch-time profile settings (step, nsys) did not apply")
        load, profile = measure(task, session, run_dir / "patch", task["profile"])
        result.update(session_key=session["key"], reused=session["reused"], ready_s=session.get("ready_s"), warm_ok=session.get("warm_ok"))
        result.update(startup=parse_startup(session["log"]), memory=memory_lines(session["log"]))
        result["loadgen"], result["profile"] = {"patch": slim(load), "stock": slim(stock)}, profile
        if patch_sha == spec.STOCK and not session["reused"]:
            key = spec.stock_result_key(spec.ServerSpec(**task["server"]), spec.WorkloadSpec(**task["workload"]))
            write_json(spec.root("data") / "runs" / "stock" / f"{key}.json", load)
        if stock is not None:
            import compare

            result["comparison"] = compare.compare(stock, load)
    finally:
        if not task["keep"]:
            result["server_stop"] = server.stop()
    result["artifacts"] = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if p.is_file())[:300]
    result["artifact_dir"] = str(run_dir)
    write_json(run_dir / "result.json", result)
    return result


def op_check(task, call_dir):
    import checks

    return checks.run(task, call_dir / "files")


def op_prep(task, call_dir):
    import prep

    return prep.run(task, call_dir / "files")


def op_serve_start(task, call_dir):
    session, _ = start_server(task, call_dir / "files", task["patch_sha"])
    return {"ok": True, "session": session}


def op_serve_verify(task, call_dir):
    restarted = server.reusable(task) is None
    session, _ = start_server(task, call_dir / "files", task["patch_sha"])
    return {"ok": server.health(session["port"]), "restarted": restarted, "session": session}


def op_exec(task, call_dir):
    files_dir = call_dir / "files"
    script = files_dir / "script.py"
    if not script.exists():
        return {"ok": False, "error": "files/script.py is missing"}
    stopped = server.stop()  # the script gets the GPU to itself
    built = tree.build(task["patch_sha"], files_dir)
    out_file = call_dir / "script_result.json"
    # The tree first, then the script's own directory (helper modules sent with --file).
    env = {**os.environ, "PYTHONPATH": f"{built}{os.pathsep}{files_dir}", "LAB_TREE": str(built), "LAB_RESULT": str(out_file)}
    env.update({str(k): str(v) for k, v in task.get("exec_env", {}).items()})
    log = call_dir / "exec.log"
    cmd = [sys.executable, str(script), *task.get("exec_args", [])]
    started = time.time()
    code, timed_out = run_group(cmd, env, max(10, task["limit"] - 30), log)
    result = {"ok": code == 0 and not timed_out, "returncode": code, "timed_out": timed_out, "server_stopped": stopped.get("stopped"),
              "script_seconds": round(time.time() - started, 1), "output_tail": server.tail(log, 12000)}  # fmt: skip
    try:
        result["script_result"] = json.loads(out_file.read_text())
    except (OSError, ValueError):
        pass
    return result


def op_exec_inproc(task, call_dir):
    """The script runs in THIS process, restored from a GPU snapshot (CUDA context and libraries already loaded)."""
    import runpy

    files_dir = call_dir / "files"
    script = files_dir / "script.py"
    if not script.exists():
        return {"ok": False, "error": "files/script.py is missing"}
    built = tree.build(task["patch_sha"], files_dir)
    out_file, log = call_dir / "script_result.json", call_dir / "exec.log"
    os.environ.update({"LAB_TREE": str(built), "LAB_RESULT": str(out_file)})
    os.environ.update({str(k): str(v) for k, v in task.get("exec_env", {}).items()})
    sys.path[:0] = [str(built), str(files_dir)]
    saved_argv, sys.argv = sys.argv, [str(script), *task.get("exec_args", [])]
    code, started = 0, time.time()
    sys.stdout.flush(), sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    with open(log, "wb") as out:
        os.dup2(out.fileno(), 1), os.dup2(out.fileno(), 2)
        try:
            runpy.run_path(str(script), run_name="__main__")
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        except BaseException:  # noqa: BLE001
            traceback.print_exc()
            code = 1
        finally:
            sys.stdout.flush(), sys.stderr.flush()
            os.dup2(saved[0], 1), os.dup2(saved[1], 2)
            os.close(saved[0]), os.close(saved[1])
            sys.argv = saved_argv
    result = {"ok": code == 0, "returncode": code, "timed_out": False, "in_process": True,
              "script_seconds": round(time.time() - started, 1), "output_tail": server.tail(log, 12000)}  # fmt: skip
    try:
        result["script_result"] = json.loads(out_file.read_text())
    except (OSError, ValueError):
        pass
    return result


OPS = {
    "check": op_check, "prep": op_prep, "run": op_run, "serve_start": op_serve_start, "serve_verify": op_serve_verify,
    "exec": op_exec, "exec_inproc": op_exec_inproc, "status": lambda task, call_dir: server.status(), "stop": lambda task, call_dir: server.stop(),
}  # fmt: skip


def main(call_dir):
    call_dir = Path(call_dir)
    started = time.time()
    task = {}
    try:
        task = json.loads((call_dir / "task.json").read_text())
        result = OPS[task["op"]](task, call_dir)
    except BaseException as exc:  # noqa: BLE001  the result file must exist whatever happened
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-6000:]}
    result.update(op=task.get("op"), entry_seconds=round(time.time() - started, 2))
    write_json(call_dir / "result.json", result)


if __name__ == "__main__":
    main(sys.argv[1])
