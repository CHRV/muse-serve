"""Profilers around a run. Every failure is reported in the returned dict and never raised: a broken profiler
must not lose a paid run.

    pre_launch(names, tree_dir, files_dir, out_dir) -> {"env": {}, "wrap": [], "profiles": {name: report}}   before the server starts
    start(names, session, out_dir) -> handle ; stop(handle) -> {name: report}                                around one load

`session` is {"pid": launch_server pid, "pgid", "port", "log"}. Names: timing, gpu_mem, pyspy, step, nsys (spec.PROFILES).
"""

import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

PROC = Path("/proc")  # a variable so that tests can point it at a fake tree
GPU_INTERVAL_S = 0.5
GPU_QUERY = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
# python/sglang/srt/observability/metrics_collector.py: queue_time :838, ttft :2041, inter-token :2051, per-output-token :2058,
# e2e :2068, counters :1856-1941. Served only with --enable-metrics (srt/arg_groups/fields/observability.py:70), which the judge's flags lack.
HISTOGRAMS = ("time_to_first_token_seconds", "queue_time_seconds", "e2e_request_latency_seconds", "inter_token_latency_seconds",
              "request_time_per_output_token_seconds")
COUNTERS = ("prompt_tokens_total", "generation_tokens_total", "cached_tokens_total", "num_requests_total", "spec_verify_calls_total")
GAUGES = ("spec_accept_length", "gen_throughput", "cache_hit_rate", "num_queue_reqs", "token_usage")
# Log lines of srt/managers/scheduler_components/metrics_reporter.py:754 (Prefill batch) and :963 (Decode batch).
STEP_LINE = re.compile(r"\[(?P<time>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?P<tag>[^\]]*)\]\s+(?P<kind>Decode|Prefill) batch(?: \[\d+\])?,\s*(?P<rest>.*)")
FIELDS = {"Decode": {"running": "#running-req", "gen_tok_s": "gen throughput (token/s)", "accept_len": "accept len", "queue": "#queue-req"},
          "Prefill": {"new_seq": "#new-seq", "new_tokens": "#new-token", "cached_tokens": "#cached-token",
                      "input_tok_s": "input throughput (token/s)", "running": "#running-req", "queue": "#queue-req"}}
# Copied from tools/step_values.py (the lines patches/step_timing.diff logs); keep in sync by hand.
REPLAY = re.compile(r"Step timing: (\w+) verify, (\d+) tokens: (context .*)$")
CONTEXT = re.compile(r"context (\d+): ([\d.]+) ms a replay \(slowest block ([\d.]+)\)")
EAGER = re.compile(r"Step timing: (\w+) verify, (\d+) tokens, context (\d+): one eager step ran (\d+) kernels for ([\d.]+) ms")
KERNELS = re.compile(r"Step timing: (\w+) verify, (\d+) tokens, context (\d+): (\d.*%.*)$")
KERNEL = re.compile(r"([\d.]+)% ([\d.]+) ms x(\d+) (.*)")


def stock_dir():
    base = os.environ.get("OKC_LAB_ROOT")  # same rule as spec.root("stock")
    return Path(base) / "stock" if base else Path("/opt/stock/python")


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=kw.pop("timeout", 60), **kw)


# ---------------------------------------------------------------- before the launch

def apply_step(tree_dir, files_dir):
    """Overlay patches/step_timing.diff (paths a/python/sglang/...) on a private copy of the tree.

    `tree_dir` is the `python` directory (contains sglang/, like /opt/stock/python) -> `patch -p2`, or the repo root
    (contains python/sglang/) -> `patch -p1`; both strip down to the same files."""
    tree = Path(tree_dir)
    if (tree / "sglang").is_dir():
        strip, shared = "-p2", tree.resolve()
    elif (tree / "python" / "sglang").is_dir():
        strip, shared = "-p1", (tree / "python").resolve()
    else:
        return {"applied": False, "error": f"{tree} holds neither sglang/ nor python/sglang/"}
    if shared == stock_dir().resolve():
        return {"applied": False, "error": f"refusing to patch the shared stock tree {stock_dir()}: pass a private copy"}
    diff = Path(files_dir) / "step_timing.diff"
    if not diff.is_file():
        return {"applied": False, "error": f"{diff} not found"}
    # -N: an applied patch is a failure (--batch would reverse it); -F0: no fuzz, a moved context is a conflict
    base = ["patch", strip, "--batch", "-N", "-F0", "--no-backup-if-mismatch", "-d", str(tree), "-i", str(diff)]
    dry = run(base + ["--dry-run"])
    if dry.returncode != 0:
        return {"applied": False, "conflict": True, "error": "step_timing.diff does not apply on top of this tree (the tested patch "
                "touches the same code?)", "patch_output": (dry.stdout + dry.stderr)[-1500:]}
    done = run(base)
    return {"applied": done.returncode == 0, "tree": str(tree), "patch_output": done.stdout[-500:]}


def pre_launch(names, tree_dir, files_dir, out_dir):
    wrap, profiles = [], {}
    for name in names:
        try:
            if name == "step":
                profiles[name] = apply_step(tree_dir, files_dir)
            elif name == "nsys":
                nsys = shutil.which("nsys")
                profiles[name] = {"available": bool(nsys)}
                if nsys:  # the report is written when the server exits, so stop it with a signal, not a kill
                    wrap = [nsys, "profile", "-o", str(Path(out_dir) / "nsys"), "--force-overwrite=true", "--trace=cuda,nvtx",
                            "--sample=none", "--cpuctxsw=none"]
                    profiles[name]["report"] = str(Path(out_dir) / "nsys.nsys-rep")
        except Exception as e:  # noqa: BLE001  a profiler must not stop the run
            profiles[name] = {"available": False, "error": f"{type(e).__name__}: {e}"}
    return {"env": {}, "wrap": wrap, "profiles": profiles}


# ---------------------------------------------------------------- gpu_mem

class GpuSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.series, self.stop_event, self.error = [], threading.Event(), None

    def sample(self):
        out = run(GPU_QUERY, timeout=10)
        if out.returncode != 0:
            raise RuntimeError(out.stderr.strip()[:300] or f"nvidia-smi exit {out.returncode}")
        row = {}
        for line in out.stdout.strip().splitlines():
            index, used = (x.strip() for x in line.split(","))
            row[index] = int(float(used))
        self.series.append([round(time.time(), 2), row])

    def run(self):
        while not self.stop_event.wait(GPU_INTERVAL_S):
            try:
                self.sample()
            except Exception as e:  # noqa: BLE001  a profiler failure is reported, never raised
                self.error = f"{type(e).__name__}: {e}"

    def report(self, out_dir):
        gpus = {}
        for _, row in self.series:
            for index, used in row.items():
                g = gpus.setdefault(index, {"peak_mib": 0, "samples": 0})
                g["peak_mib"], g["samples"], g["last_mib"] = max(g["peak_mib"], used), g["samples"] + 1, used
        (Path(out_dir) / "gpu_mem.json").write_text(json.dumps(self.series))
        return {"available": True, "interval_s": GPU_INTERVAL_S, "gpus": gpus, "series_length": len(self.series),
                "series_file": "gpu_mem.json", "sampler_error": self.error}


def start_gpu_mem(session, out_dir):
    sampler = GpuSampler()
    sampler.sample()  # raises here (reported as unavailable) when nvidia-smi is missing or broken
    sampler.start()
    return sampler


def stop_gpu_mem(sampler, out_dir):
    sampler.stop_event.set()
    sampler.join(10)
    return sampler.report(out_dir)


# ---------------------------------------------------------------- pyspy

def processes():
    """{pid: (ppid, pgid, cpu ticks, title)} from /proc. The title is what setproctitle set (it rewrites cmdline)."""
    table = {}
    for d in PROC.iterdir():
        try:
            if not d.name.isdigit():
                continue
            rest = (d / "stat").read_text()
            rest = rest[rest.rindex(")") + 2:].split()
            title = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            table[int(d.name)] = (int(rest[1]), int(rest[2]), int(rest[11]) + int(rest[12]), title)
        except (OSError, ValueError, IndexError):
            continue
    return table


def find_scheduler(session):
    """Rank 0's scheduler process. srt/managers/scheduler.py:6294 titles it `sglang::scheduler[_DPn][_PPn]..[_TPn][_EPn]`."""
    table, root = processes(), session["pid"]
    mine = {root}
    grew = True
    while grew:  # descendants (plus the server's process group: the scheduler is spawned, so it may be re-parented)
        new = {p for p, (ppid, pgid, _, _) in table.items() if (ppid in mine or pgid == session.get("pgid")) and p not in mine}
        mine |= new
        grew = bool(new)
    mine.discard(root)
    named = sorted(p for p in mine if re.match(r"sglang::scheduler(?!\S*_TP[1-9])", table[p][3]))
    if named:
        return named[0], table[named[0]][3], "process title"
    if not mine:
        raise RuntimeError("no child process of the server found")
    busiest = max(mine, key=lambda p: table[p][2])
    return busiest, table[busiest][3], "fallback: the child with the most CPU time"


def start_pyspy(session, out_dir):
    exe = shutil.which("py-spy")
    if not exe:
        return {"available": False, "error": "py-spy not found"}
    pid, title, how = find_scheduler(session)
    out, log = Path(out_dir) / "pyspy.speedscope.json", Path(out_dir) / "pyspy.log"
    # --nonblocking: do not pause the scheduler to read its stack (a paused scheduler would distort the measurement)
    cmd = [exe, "record", "--format", "speedscope", "--nonblocking", "--pid", str(pid), "-o", str(out)]
    with log.open("wb") as sink:
        proc = subprocess.Popen(cmd, stdout=sink, stderr=subprocess.STDOUT)
    time.sleep(1.0)
    if proc.poll() is not None:
        return {"available": False, "error": f"py-spy exited {proc.returncode}: {log.read_text(errors='replace')[-400:]}", "pid": pid}
    return {"proc": proc, "pid": pid, "title": title, "found_by": how, "file": out, "log": log}


def stop_pyspy(state, out_dir):
    if "proc" not in state:
        return state
    proc = state["proc"]
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)  # py-spy writes its file on SIGINT
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    size = state["file"].stat().st_size if state["file"].exists() else 0
    return {"available": size > 0, "pid": state["pid"], "title": state["title"], "found_by": state["found_by"], "file": str(state["file"]),
            "size_bytes": size, "exit_code": proc.returncode, "log_tail": state["log"].read_text(errors="replace")[-300:]}


# ---------------------------------------------------------------- timing

def scrape(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
            return parse_metrics(r.read().decode())
    except Exception as e:  # noqa: BLE001  a profiler failure is reported, never raised
        return {"error": f"{type(e).__name__}: {e} (the server needs --enable-metrics)"}


def parse_metrics(text):
    """{sample name: sum over labels}, buckets as {(name, le): sum}. Only sglang:* samples."""
    out = {}
    for line in text.splitlines():
        m = re.match(r'(sglang:\w+?)(\{(.*)\})? ([-+\deE.naif]+)$', line.strip())
        if not m:
            continue
        key = m[1]
        if m[1].endswith("_bucket"):
            key = (m[1], re.search(r'le="([^"]+)"', m[3] or "").group(1))
        out[key] = out.get(key, 0.0) + float(m[4])
    return out


def quantile(buckets, q):
    """Estimate from cumulative bucket counts [(le, count)], linear inside the bucket; None without data."""
    total = buckets[-1][1] if buckets else 0
    if not total:
        return None
    prev_le, prev_c = 0.0, 0.0
    for le, c in buckets:
        if c >= q * total:
            if le == float("inf") or c == prev_c:
                return prev_le if le == float("inf") else le
            return prev_le + (le - prev_le) * (q * total - prev_c) / (c - prev_c)
        prev_le, prev_c = le, c


def metrics_delta(before, after):
    if "error" in before or "error" in after:
        return {"available": False, "error": (before.get("error") or after.get("error"))}
    d = lambda k: after.get(k, 0.0) - before.get(k, 0.0)
    out = {"available": True, "histograms": {}, "counters": {c: d(f"sglang:{c}") for c in COUNTERS},
           "gauges_after": {g: after.get(f"sglang:{g}") for g in GAUGES}}
    for h in HISTOGRAMS:
        count, total = d(f"sglang:{h}_count"), d(f"sglang:{h}_sum")
        buckets = sorted((float(k[1]), v - before.get(k, 0.0)) for k, v in after.items()
                         if isinstance(k, tuple) and k[0] == f"sglang:{h}_bucket")
        out["histograms"][h] = {"count": count, "sum": total, "mean": total / count if count else None,
                                "p50_estimate": quantile(buckets, 0.5), "p90_estimate": quantile(buckets, 0.9)}
    return out


def parse_step_log(text, tag="TP0"):
    """Per-step lines of rank 0 (lines with another TPn tag are skipped): {"Decode": [row], "Prefill": [row]}."""
    rows = {"Decode": [], "Prefill": []}
    for line in text.splitlines():
        m = STEP_LINE.search(line)
        if not m or re.search(r"TP(\d+)", m["tag"]) and not re.search(rf"\b{tag}\b", m["tag"]):
            continue
        row = {"time": m["time"]}
        for key, label in FIELDS[m["kind"]].items():
            v = re.search(re.escape(label) + r":\s*(-?[\d.]+)", m["rest"])
            row[key] = float(v[1]) if v else None
        rows[m["kind"]].append(row)
    return rows


def summarize_steps(rows):
    out = {}
    for kind, items in rows.items():
        out[kind.lower()] = {"lines": len(items)}
        for key in FIELDS[kind]:
            xs = [r[key] for r in items if r[key] is not None]
            if xs:
                out[kind.lower()][key] = {"mean": sum(xs) / len(xs), "max": max(xs)}
    return out


def step_values(text):
    """The decode step's graph times from the step-timing patch's log lines (same rules as tools/step_values.py:parse)."""
    replays, eager = {}, {}
    for line in text.splitlines():
        if m := EAGER.search(line):
            eager[(m[1], int(m[2]))] = [int(m[3]), int(m[4]), float(m[5]), []]
        elif m := KERNELS.search(line):
            cells = [KERNEL.match(c.strip()) for c in m[4].split(" | ")]
            if (m[1], int(m[2])) in eager:
                eager[(m[1], int(m[2]))][3] += [{"pct": float(c[1]), "ms": float(c[2]), "count": int(c[3]), "name": c[4]} for c in cells if c]
        elif m := REPLAY.search(line):
            replays[(m[1], int(m[2]))] = {c: {"ms": float(ms), "slowest_block_ms": float(slow)} for c, ms, slow in CONTEXT.findall(m[3])}
    return {"found": bool(replays), "replays": {f"{r}/{t}": v for (r, t), v in replays.items()},
            "eager": {f"{r}/{t}": {"context": c, "kernels": n, "ms": ms, "top": top} for (r, t), (c, n, ms, top) in eager.items()}}


def start_timing(session, out_dir):
    log = Path(session["log"])
    return {"port": session["port"], "log": log, "offset": log.stat().st_size if log.exists() else 0, "before": scrape(session["port"]),
            "t0": time.time()}


def stop_timing(state, out_dir):
    out = {"seconds": time.time() - state["t0"], "metrics": metrics_delta(state["before"], scrape(state["port"]))}
    text = state["log"].read_bytes()[state["offset"]:].decode(errors="replace") if state["log"].exists() else ""
    rows = parse_step_log(text)
    (Path(out_dir) / "server_steps.json").write_text(json.dumps(rows))  # the lines written to the log during the load
    out["server_log"] = summarize_steps(rows)
    out["server_log"]["rows_file"] = "server_steps.json"
    return out


# ---------------------------------------------------------------- orchestrator interface

STARTERS = {"timing": (start_timing, stop_timing), "gpu_mem": (start_gpu_mem, stop_gpu_mem), "pyspy": (start_pyspy, stop_pyspy)}


def start(names, session, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    handle = {"names": list(names), "session": session, "out_dir": out_dir, "state": {}, "reports": {}}
    for name in names:
        if name in STARTERS:
            try:
                handle["state"][name] = STARTERS[name][0](session, out_dir)
            except Exception as e:  # noqa: BLE001  a profiler failure is reported, never raised
                handle["reports"][name] = {"available": False, "error": f"{type(e).__name__}: {e}"}
    return handle


def stop(handle):
    reports = dict(handle["reports"])
    for name, state in handle["state"].items():
        try:
            reports[name] = STARTERS[name][1](state, handle["out_dir"])
        except Exception as e:  # noqa: BLE001  a profiler failure is reported, never raised
            reports[name] = {"available": False, "error": f"{type(e).__name__}: {e}"}
    if "step" in handle["names"]:
        try:  # the step values are logged at server start, so read the whole log
            log = Path(handle["session"]["log"])
            reports["step"] = step_values(log.read_text(errors="replace") if log.exists() else "")
        except Exception as e:  # noqa: BLE001  a profiler failure is reported, never raised
            reports["step"] = {"found": False, "error": f"{type(e).__name__}: {e}"}
    return reports
