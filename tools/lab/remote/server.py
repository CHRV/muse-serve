"""The server session: flags, launch, wait, stop. One server at a time, in its own process session.

`session.json` in the work directory survives between calls, so a later call with the same key reuses the server.
Test hooks (never set in production): OKC_LAB_FAKE_SERVER (command that replaces sglang.launch_server) and OKC_LAB_PORT.
"""

import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from functools import cache
from pathlib import Path

import spec

CACHE_ENV = {  # defaults; the image sets the same values
    "SGLANG_CACHE_DIR": "sglang",
    "SGLANG_JIT_CACHE_DIR": "sglang/jit",
    "SGLANG_CUTE_AOT_CACHE_DIR": "sglang/cute_aot",
    "TRITON_CACHE_DIR": "triton",
    "CUTE_DSL_CACHE_DIR": "cute",
    "TORCH_EXTENSIONS_DIR": "torch",
}
NO_PRE = {"env": {}, "wrap": []}
SIM_MARKER = "okc_lab_sim: pid"  # logged by the simulation plugin in every process where it loads


def port():
    return int(os.environ.get("OKC_LAB_PORT", spec.PORT))


def session_file():
    return spec.root("work") / "session.json"


# ---- flags --------------------------------------------------------------------------------------------------------


def parse_flags_text(text):
    """Tokens of a `flags` file: comment and blank lines are skipped."""
    tokens = []
    for line in text.splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            tokens += shlex.split(line)
    return tokens


def merge_flags(*lists):
    """Concatenate flag lists; a later `--name value...` replaces an earlier one with the same name."""
    groups = {}
    for tokens in lists:
        name = None
        for token in tokens:
            if token.startswith("--"):
                name, _, inline = token.partition("=")
                groups.pop(name, None)
                groups[name] = [f"{name}={inline}"] if inline else [name]
            elif name is not None:
                groups[name].append(token)
    return [token for group in groups.values() for token in group]


@cache
def _declared_fields(stock):
    fields = Path(stock) / "sglang" / "srt" / "arg_groups" / "fields"
    return "".join(path.read_text(errors="ignore") for path in sorted(fields.glob("*.py")))


def stock_has_flag(field):
    """True when the stock tree declares this server argument (searched by its python field name)."""
    return f"{field}:" in _declared_fields(str(spec.root("stock")))


def flags(task, model_dirs, overrides):
    """The full launch_server argument list for this task."""
    server = task["server"]
    fixed = ["--model-path", str(model_dirs["target"]), "--speculative-draft-model-path", str(model_dirs["draft"])]
    lab = ["--tp-size", str(server["tp"]), "--ep-size", str(server["tp"]), "--hicache-size", str(server["hicache_gb"])]
    if server["weights"] == "dummy":
        lab += ["--load-format", "dummy"]
        if stock_has_flag("speculative_draft_load_format"):
            lab += ["--speculative-draft-load-format", "dummy"]
    lab += ["--host", "127.0.0.1", "--port", str(port()), "--enable-metrics"]
    if stock_has_flag("skip_server_warmup"):
        lab.append("--skip-server-warmup")
    return merge_flags(
        fixed, spec.FIXED_FLAGS, parse_flags_text(server["flags_text"]), lab, overrides.get("flags", []), server["extra_flags"]
    )


# ---- processes ----------------------------------------------------------------------------------------------------


def alive(pid):
    """True while the process runs (a zombie does not count)."""
    try:
        if os.waitpid(pid, os.WNOHANG)[0]:
            return False
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
        state = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return state != "Z"


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def gpu_pids():
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, timeout=20, check=False
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    return [line for line in done.stdout.split() if line.isdigit()]


def read_session():
    try:
        return json.loads(session_file().read_text())
    except (OSError, ValueError):
        return None


def tail(path, size=4000):
    try:
        return Path(path).read_text(errors="replace")[-size:]
    except OSError:
        return ""


def health(base_port=None, timeout=3):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{base_port or port()}/health", timeout=timeout) as reply:
            return reply.status == 200
    except (OSError, ValueError):
        return False


def status():
    session = read_session()
    if not session:
        return {"ok": True, "running": False}
    return {"ok": True, "running": alive(session["pid"]), "healthy": health(session["port"]), "session": session}


def stop(grace=30, gpu_wait=60):
    """SIGTERM the server's process group, SIGKILL after `grace` seconds, then wait for the GPU to be free."""
    session = read_session()
    if not session:
        return {"ok": True, "stopped": False, "reason": "no session"}
    pgid = session["pgid"]
    killed = False
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 15)):
        if not group_alive(pgid):
            break
        killed = sig == signal.SIGKILL
        os.killpg(pgid, sig)
        end = time.monotonic() + wait
        while group_alive(pgid) and time.monotonic() < end:
            alive(session["pid"])  # reaps the server if it is our child
            time.sleep(0.2)
    end = time.monotonic() + gpu_wait
    while gpu_pids() and time.monotonic() < end:
        time.sleep(1)
    session_file().unlink(missing_ok=True)
    return {"ok": not group_alive(pgid), "stopped": True, "sigkill": killed, "gpu_busy": gpu_pids()}


def plugin_loaded(log):
    try:
        return SIM_MARKER in Path(log).read_text(errors="replace")
    except OSError:
        return False


def wait_ready(session, limit, marker_after=180):
    """Poll /health; fail fast if the server died or the simulation plugin did not load. Raises RuntimeError with the log tail.

    Without the plugin the server would wait for 8 ranks: a silent hang on a GPU we pay for.
    """
    start = time.monotonic()
    marker_checked = False
    while time.monotonic() - start < limit:
        if not alive(session["pid"]):
            raise RuntimeError(f"server died during startup; log tail:\n{tail(session['log'])}")
        ready = health(session["port"])
        if ready or (not marker_checked and time.monotonic() - start > marker_after):
            marker_checked = True
            if not plugin_loaded(session["log"]):
                raise RuntimeError(f"the simulation plugin did not load ({SIM_MARKER!r} not in the log); log tail:\n{tail(session['log'])}")
        if ready:
            return time.time() - session["started"]
        time.sleep(1)
    raise RuntimeError(f"server not healthy after {limit} s; log tail:\n{tail(session['log'])}")


def warm(session):
    """One tiny chat request, so first-request work is done before the measurement. True on HTTP 200; never raises."""
    body = {"model": "default", "messages": [{"role": "user", "content": "Hi"}], "max_completion_tokens": 8, "temperature": 0}
    request = urllib.request.Request(
        f"http://127.0.0.1:{session['port']}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as reply:
            reply.read()
            return reply.status == 200
    except (OSError, ValueError):
        return False


def key_of(task):
    return spec.server_key(task.get("server_code_sha", ""), task["patch_sha"], spec.ServerSpec(**task["server"]))


def reusable(task):
    """The live, healthy session whose key is this task's key, or None."""
    session = read_session()
    if session and session["key"] == key_of(task) and alive(session["pid"]) and health(session["port"]):
        return session
    return None


def launch_command(argv):
    fake = os.environ.get("OKC_LAB_FAKE_SERVER")
    return shlex.split(fake) + argv if fake else [sys.executable, "-m", "sglang.launch_server", *argv]


def ensure(task, files_dir, tree_dir, pre, ready_limit=None):
    """A healthy server for this task's key: reuse the live session, else stop any other and start a new one."""
    session = reusable(task)
    if session:
        return {**session, "reused": True}
    stop()
    from sim import config  # the rank-subset/truncation plugin, written separately

    models = spec.root("data") / "models"
    model_dirs = {"target": models / "target", "draft": models / "draft"}
    overrides = config.launch_overrides(task["server"], model_dirs["target"])
    argv = flags(task, model_dirs, overrides)
    env = {**os.environ, **{k: str(spec.root("cache") / v) for k, v in CACHE_ENV.items() if k not in os.environ}}
    env.update(spec.FIXED_ENV)
    env.update(task["server"]["env"])
    env.update(overrides.get("env", {}))
    env.update(pre.get("env", {}))
    paths = [str(tree_dir), *overrides.get("pythonpath", [])] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    log_dir = spec.root("data") / "runs" / task["run_id"]
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"server_{task['patch_sha'][:8]}.log"
    with log.open("ab") as out:
        proc = subprocess.Popen(
            [*pre.get("wrap", []), *launch_command(argv)], env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
    session = {
        "key": key_of(task), "pid": proc.pid, "pgid": proc.pid, "port": port(), "log": str(log), "tree": str(tree_dir),
        "patch_sha": task["patch_sha"], "started": time.time(), "argv": argv, "reused": False,
    }  # fmt: skip
    session_file().parent.mkdir(parents=True, exist_ok=True)
    session_file().write_text(json.dumps(session))
    try:
        session["ready_s"] = wait_ready(session, ready_limit or max(60, task["limit"] - 60))
    except RuntimeError:
        stop()
        raise
    return session
