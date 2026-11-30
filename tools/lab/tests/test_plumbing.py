"""Plumbing tests: no Modal, no GPU, no network. Run: python3 tools/lab/tests/test_plumbing.py (or pytest).

The server is a tiny http.server (OKC_LAB_FAKE_SERVER); sim, loadgen, compare and profile are stubbed.
"""

import contextlib
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
import traceback
import types
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parents[1]
PIN = REPO / "work/out_ab/stock_pin/python"
sys.path.insert(0, str(LAB))
sys.path.append(str(LAB / "remote"))

import executor
import lab
import spec

FAKE_SERVER = """
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
print("fake argv:", " ".join(sys.argv[1:]), flush=True)
print("PYTHONPATH=" + os.environ.get("PYTHONPATH", ""), flush=True)
print("okc_lab_sim: pid 0, settings fake", flush=True)
print("[2026-11-16 00:00:00 TP0 EP0] Load weight end. avail mem=100.00 GB", flush=True)
print("[2026-11-16 00:00:01] Engine startup timings (s): load_weight=1.50, kv_cache_allocation=0.25, scheduler_e2e=9.0, "
      "cuda_graph={prefill=2.0, decode=0.00, target_verify=1.0}, tokenizer_e2e=10.0", flush=True)
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = json.dumps({"choices": [{"message": {"content": "hello"}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"""
STOCK_SOURCE = "A = 1\nB = 2\nC = 3\n"
PATCH = """diff --git a/python/sglang/mod.py b/python/sglang/mod.py
--- a/python/sglang/mod.py
+++ b/python/sglang/mod.py
@@ -1,3 +1,3 @@
 A = 1
-B = 2
+B = 22
 C = 3
diff --git a/python/sglang/new.py b/python/sglang/new.py
new file mode 100644
--- /dev/null
+++ b/python/sglang/new.py
@@ -0,0 +1 @@
+X = 1
"""


@contextlib.contextmanager
def lab_root(fake_server=False):
    """A fake container filesystem under OKC_LAB_ROOT with a tiny stock tree."""
    saved = {k: os.environ.get(k) for k in ("OKC_LAB_ROOT", "OKC_LAB_FAKE_SERVER", "OKC_LAB_PORT")}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "stock/sglang/srt/arg_groups/fields").mkdir(parents=True)
        (root / "stock/sglang/mod.py").write_text(STOCK_SOURCE)
        (root / "stock/sglang/srt/arg_groups/fields/serving.py").write_text("skip_server_warmup: A[bool, 'x'] = False\n")
        (root / "stock/sglang/srt/arg_groups/fields/spec.py").write_text("speculative_draft_load_format: A[str, 'x'] = 'auto'\n")
        for name in ("work", "cache", "data/models/target", "data/models/draft"):
            (root / name).mkdir(parents=True)
        os.environ["OKC_LAB_ROOT"] = str(root)
        if fake_server:
            (root / "fake_server.py").write_text(FAKE_SERVER)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                os.environ["OKC_LAB_PORT"] = str(sock.getsockname()[1])
            os.environ["OKC_LAB_FAKE_SERVER"] = f"{sys.executable} {root / 'fake_server.py'}"
        try:
            yield root
        finally:
            for key, value in saved.items():
                os.environ.pop(key, None) if value is None else os.environ.__setitem__(key, value)


def make_bundle(entry_source, extra_members=()):
    """A tar.gz bundle holding entry.py (and optional raw members) for executor tests."""
    import gzip

    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
        for name, data in [("entry.py", textwrap.dedent(entry_source).encode()), *extra_members]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return raw.getvalue()


def task_for(op, **kw):
    return spec.make_task(op, run_id=kw.pop("run_id", "t1"), limit=kw.pop("limit", 60), **kw)


# ---- client ---------------------------------------------------------------------------------------------------------


def test_bundle_is_deterministic():
    first, second = lab.build_bundle(), lab.build_bundle()
    assert first == second and spec.sha(first) == spec.sha(second)
    with tarfile.open(fileobj=io.BytesIO(first), mode="r:gz") as tar:
        names = [m.name for m in tar.getmembers()]
        assert names == sorted(names)
        assert {m.mtime for m in tar.getmembers()} == {0}
    assert {"entry.py", "spec.py", "server.py", "tree.py"} <= set(names)
    assert not [n for n in names if "__pycache__" in n or n.startswith("tests") or n.endswith(".pyc")]


def test_dry_run_prints_the_task_and_never_calls_modal():
    calls = []
    original = lab.call
    lab.call = lambda *a, **k: calls.append(a)
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = lab.main(["run", "--dry", "--gpus", "2", "--users", "1,4", "--flag", "--hicache-size 4", "--profile", "step,gpu_mem"])
        text = out.getvalue()
        task = json.loads(text[text.index("\n{\n") :])
        assert code == 0 and not calls
        assert task["op"] == "run" and task["server"]["live"] == 2 and task["workload"]["users"] == [1, 4]
        assert task["server"]["extra_flags"] == ["--hicache-size", "4"] and "step" in task["profile"]
        assert "cost bound" in text and "step_timing.diff" in text
        with contextlib.redirect_stdout(io.StringIO()):  # a GPU launch without --yes is refused
            assert lab.main(["run", "--gpus", "1"]) == 2 and not calls
    finally:
        lab.call = original


def test_check_rules_on_synthetic_diffs():
    checks = lab.remote_module("checks")
    good = PATCH.encode()
    assert checks.static_problems(good) == []
    assert any("model_loader" in p for p in checks.static_problems(good.replace(b"mod.py", b"srt/model_loader/x.py")))
    assert any("only paths under" in p for p in checks.static_problems(good.replace(b"python/sglang/new.py", b"setup.py")))
    assert any("added line" in p for p in checks.static_problems(good + b"+" + b"x" * 401 + b"\n"))
    assert any("limit is" in p for p in checks.static_problems(good + b"+" + b"x" * 400_000 + b"\n"))
    assert any("rename" in p for p in checks.static_problems(good + b"\nrename from a.py\n"))
    assert any("binary" in p for p in checks.static_problems(good + b"\nGIT binary patch\n"))


def test_scratch_apply_on_a_fake_tree_and_a_syntax_error():
    checks = lab.remote_module("checks")
    with lab_root() as root:
        shutil.copytree(root / "stock", root / "pin/python")  # the layout of work/out_ab/stock_pin
        touched, problems = checks.scratch_apply(PATCH.encode(), root / "pin/python")
        assert problems == [] and touched == ["python/sglang/mod.py", "python/sglang/new.py"]
        bad = PATCH.replace("+X = 1", "+X = (").encode()
        assert any("SyntaxError" in p for p in checks.scratch_apply(bad, root / "pin/python")[1])
        wrong = PATCH.replace("-B = 2", "-B = 3").encode()
        assert any("does not apply" in p for p in checks.scratch_apply(wrong, root / "pin/python")[1])


def test_real_patch_diff_passes_the_local_checks():
    checks = lab.remote_module("checks")
    diff = (REPO / "patch.diff").read_bytes()
    assert checks.static_problems(diff) == []
    if PIN.exists():
        touched, problems = checks.scratch_apply(diff, PIN)
        assert problems == [] and touched
        with contextlib.redirect_stdout(io.StringIO()):
            assert lab.main(["check", str(REPO / "patch.diff")]) == 0


# ---- bundle code ----------------------------------------------------------------------------------------------------


def test_tree_build_is_idempotent_and_never_touches_stock():
    import tree

    with lab_root() as root:
        files = root / "files"
        files.mkdir()
        (files / "patch.diff").write_text(PATCH)
        sha = spec.sha(PATCH)
        python_dir = tree.build(sha, files)
        assert (python_dir / "sglang/mod.py").read_text() == "A = 1\nB = 22\nC = 3\n"
        assert (python_dir / "sglang/new.py").exists()
        assert (root / "stock/sglang/mod.py").read_text() == STOCK_SOURCE and not (root / "stock/sglang/new.py").exists()
        (python_dir / "sglang/mod.py").write_text("marker\n")  # a second build must not redo the work
        assert tree.build(sha, files) == python_dir and (python_dir / "sglang/mod.py").read_text() == "marker\n"
        assert tree.build(spec.STOCK, files) == root / "stock"
        assert tree.build(sha, files, variant="prof") != python_dir
        try:
            tree.build("0" * 64, files)
            raise AssertionError("a sha mismatch must raise")
        except ValueError:
            pass
        assert len(tree.stock_hash()) == 64 and tree.stock_hash() == tree.manifest_hash(root / "stock")


def test_flags_merge_and_replace():
    import server

    with lab_root() as root:
        flags_text = "# comment\n\n--tp-size 8\n--ep-size 8\n--hicache-size 160\n--mem-fraction-static 0.85\n--enable-hierarchical-cache\n"
        task = task_for("run", server=spec.ServerSpec(hicache_gb=4, flags_text=flags_text, extra_flags=["--mem-fraction-static", "0.8"]))
        dirs = {"target": root / "t", "draft": root / "d"}
        argv = server.flags(task, dirs, {"flags": ["--disable-custom-all-reduce", "--hicache-size=2"], "env": {}})
        text = " ".join(argv)
        assert argv[:2] == ["--model-path", str(root / "t")] and "--speculative-draft-model-path" in argv
        assert text.count("--hicache-size") == 1 and "--hicache-size=2" in argv  # the sim override came after the lab value
        assert text.count("--mem-fraction-static") == 1 and "--mem-fraction-static 0.8" in text  # extra_flags win
        assert "--quantization modelopt_fp4" in text and "--enable-hierarchical-cache" in text and "#" not in text
        assert "--load-format dummy" in text and "--speculative-draft-load-format dummy" in text
        assert "--skip-server-warmup" in argv and "--enable-metrics" in argv and f"--port {server.port()}" in text
        assert argv.index("--disable-custom-all-reduce") > argv.index("--enable-metrics")
        real = task_for("run", server=spec.ServerSpec(weights="real", flags_text=flags_text))
        assert "--load-format" not in server.flags(real, dirs, {})
        (root / "stock/sglang/srt/arg_groups/fields/serving.py").unlink()
        server._declared_fields.cache_clear()
        assert "--skip-server-warmup" not in server.flags(task, dirs, {})
    assert server.merge_flags(["--a", "1", "--b"], ["--a", "2", "3"]) == ["--b", "--a", "2", "3"]


def test_small_parsers():
    import entry
    import prep

    line = (
        "[2026-11-15 06:54:52] Engine startup timings (s): load_weight=49.13, scheduler_e2e=283.37, "
        "cuda_graph={prefill=58.88, decode=0.00}, tokenizer_e2e=301.07"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".log") as log:
        log.write("noise\n" + line + "\n[x TP0 EP0] Load weight end. avail mem=1.0 GB\n[x TP1 EP1] avail mem=1.0 GB\n")
        log.flush()
        parsed = entry.parse_startup(log.name)
        assert parsed == {"load_weight": 49.13, "scheduler_e2e": 283.37, "tokenizer_e2e": 301.07, "cuda_graph": {"prefill": 58.88, "decode": 0.0}}
        assert len(entry.memory_lines(log.name)) == 1
    assert prep.find_key({"a": {"dflash_config": {"target_layer_ids": [1, 2]}}}, "target_layer_ids") == [1, 2]
    os.environ["HF_TOKEN"] = "secret-value"
    try:
        assert "secret-value" not in prep.scrub("boom secret-value boom")
    finally:
        del os.environ["HF_TOKEN"]
    checks = lab.remote_module("checks")
    assert checks.module_names(["python/sglang/srt/a/__init__.py", "python/sglang/b.py", "python/sglang/c.json"]) == ["sglang.srt.a", "sglang.b"]


def install_stubs(calls):
    """Stub the modules written elsewhere: sim.config, loadgen, compare, profilers."""
    sim, config = types.ModuleType("sim"), types.ModuleType("sim.config")
    config.launch_overrides = lambda server, model_dir: {"pythonpath": ["/sim/path"], "env": {"OKC_LAB_SIM": "{}"}, "flags": ["--fake-flag", "1"]}
    sim.config = config

    def run(base_url, workload, model_dir, out_dir):
        with __import__("urllib.request").request.urlopen(base_url + "/health", timeout=5) as reply:
            assert reply.status == 200
        calls.append(("loadgen", base_url, workload["users"], str(model_dir)))
        result = {"workload": workload, "loads": [{"users": 1, "requests": [{"user": 0, "turn": 0}], "summary": {}}]}
        Path(out_dir, "loadgen.json").write_text(json.dumps(result))
        return result

    loadgen = types.SimpleNamespace(run=run)
    compare = types.SimpleNamespace(compare=lambda stock, patch: calls.append(("compare",)) or {"tokens_equal": True, "loads": []})
    prof = types.SimpleNamespace(
        pre_launch=lambda names, tree_dir, files_dir, out_dir: calls.append(("pre_launch", names)) or {"env": {"LAB_PRE": "1"}, "wrap": []},
        start=lambda names, session, out_dir: calls.append(("start", names)) or {"h": 1},
        stop=lambda handle: calls.append(("stop",)) or {"timing": {"ok": True}},
    )
    stubs = {"sim": sim, "sim.config": config, "loadgen": loadgen, "compare": compare, "profilers": prof}
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    return saved


def remove_stubs(saved):
    for name, module in saved.items():
        sys.modules.pop(name, None)
        if module is not None:
            sys.modules[name] = module


def call_entry(root, task, with_patch=True):
    import entry

    call_dir = root / "work/calls" / task["run_id"]
    (call_dir / "files").mkdir(parents=True, exist_ok=True)
    if with_patch:
        (call_dir / "files/patch.diff").write_text(PATCH)
    (call_dir / "task.json").write_text(json.dumps({**task, "bundle_sha": "b" * 64}))
    entry.main(call_dir)
    return json.loads((call_dir / "result.json").read_text())


def test_entry_run_flow_with_a_fake_server():
    import server

    calls = []
    saved = install_stubs(calls)
    try:
        with lab_root(fake_server=True) as root:
            patch_sha = spec.sha(PATCH)
            task = task_for("run", run_id="r1", patch_sha=patch_sha, baseline="cached", profile=["gpu_mem"], keep=True)
            result = call_entry(root, task)
            assert result["ok"], result
            assert result["startup"]["load_weight"] == 1.5 and result["startup"]["cuda_graph"]["prefill"] == 2.0
            assert result["stock_source"].startswith("fresh") and result["comparison"] == {"tokens_equal": True, "loads": []}
            assert result["reused"] is False and result["profile"] == {"timing": {"ok": True}} and not result["warnings"]
            assert "loadgen.json" in " ".join(result["artifacts"]) and (root / "data/runs/r1/result.json").exists()
            assert [c[0] for c in calls].count("loadgen") == 2
            assert ("pre_launch", ["gpu_mem"]) in calls and ("start", ["gpu_mem", "timing"]) in calls
            stock_log = (root / "data/runs/r1/server_stock.log").read_text()
            patched_log = (root / "data/runs/r1" / f"server_{patch_sha[:8]}.log").read_text()
            assert str(root / "stock") in stock_log and "--load-format dummy" in stock_log
            assert str(root / "work/tree" / patch_sha / "python") in patched_log
            assert "/sim/path" in patched_log and "--fake-flag 1" in patched_log
            assert server.status()["running"] and server.status()["healthy"]  # keep=True
            second = call_entry(root, task_for("run", run_id="r2", patch_sha=patch_sha, baseline="cached", profile=["gpu_mem"], keep=False))
            assert second["ok"] and second["reused"] is True and second["stock_source"].startswith("cache")
            assert not server.status()["running"] and not server.read_session()
            stock_only = call_entry(root, task_for("run", run_id="r3", baseline="none", keep=False), with_patch=False)
            assert stock_only["ok"] and stock_only["patch_sha"] == spec.STOCK
    finally:
        server.stop()
        remove_stubs(saved)


def test_entry_writes_a_result_on_exceptions():
    with lab_root() as root:
        failed = call_entry(root, task_for("exec", run_id="e1"), with_patch=False)  # no script.py
        assert failed["ok"] is False and "script.py" in failed["error"]
        call_dir = root / "work/calls/e2"
        call_dir.mkdir(parents=True)
        (call_dir / "task.json").write_text(json.dumps({"op": "run"}))  # incomplete task
        import entry

        entry.main(call_dir)
        broken = json.loads((call_dir / "result.json").read_text())
        assert broken["ok"] is False and "traceback" in broken


def test_entry_exec_runs_a_script_with_the_tree_on_pythonpath():
    with lab_root() as root:
        call_dir = root / "work/calls/x1"
        (call_dir / "files").mkdir(parents=True)
        (call_dir / "files/script.py").write_text("import os; print('PP=' + os.environ['PYTHONPATH'])\n")
        task = task_for("exec", run_id="x1")
        (call_dir / "task.json").write_text(json.dumps(task))
        import entry

        entry.main(call_dir)
        result = json.loads((call_dir / "result.json").read_text())
        assert result["ok"] and f"PP={root / 'stock'}" in result["output_tail"]


# ---- executor -------------------------------------------------------------------------------------------------------

ECHO = """
import json, sys, runpy
from pathlib import Path
call = Path(sys.argv[1])
task = json.loads((call / "task.json").read_text())
import executor
Path(call / "result.json").write_text(json.dumps({
    "ok": True, "op": task["op"], "bundle_sha": task["bundle_sha"], "forked_attr": getattr(executor, "FORK_MARK", None),
    "patch_file": (call / "files/patch.diff").read_text(), "cwd": __import__("os").getcwd()}))
print("hello from the entry")
"""


class FakeVolume:
    def __init__(self):
        self.commits = self.reloads = 0

    def commit(self):
        self.commits += 1

    def reload(self):
        self.reloads += 1


def test_executor_runs_the_entry_in_a_forked_child():
    with lab_root():
        volume = FakeVolume()
        executor.VOLUMES[:] = [volume]
        executor.FORK_MARK = "inherited"  # anything imported or set before the fork is visible in the child
        bundle = make_bundle(ECHO)
        result = executor.execute(bundle, task_for("status"), {"patch.diff": b"diff-bytes"})
        assert result["ok"] and result["returncode"] == 0 and not result["timed_out"], result
        assert result["forked_attr"] == "inherited" and result["patch_file"] == "diff-bytes"
        assert result["bundle_sha"] == spec.sha(bundle) and "hello from the entry" in result["stdout_tail"]
        assert volume.commits == 1 and volume.reloads == 1 and result["seconds"] >= 0
        assert executor.unpack_bundle(bundle) == executor.unpack_bundle(bundle)  # idempotent
        assert executor.stop_server()["ok"] is not None  # uses the last bundle seen
    executor.VOLUMES[:] = []


def test_executor_failures_never_raise():
    with lab_root():
        crash = executor.execute(make_bundle("raise RuntimeError('boom')"), task_for("status"), {})
        assert crash["ok"] is False and "no result.json" in crash["error"] and "RuntimeError: boom" in crash["stderr_tail"]
        bad_exit = "import json, sys\nopen(sys.argv[1] + '/result.json', 'w').write(json.dumps({'ok': True}))\nsys.exit(3)\n"
        coded = executor.execute(make_bundle(bad_exit), task_for("status"), {})
        assert coded["ok"] is False and coded["returncode"] == 3
        for member in ("../evil.py", "/abs/evil.py"):
            hostile = executor.execute(make_bundle("pass", [(member, b"x")]), task_for("status"), {})
            assert hostile["ok"] is False and "unsafe path" in hostile["error"]
        link = io.BytesIO()
        import gzip

        with gzip.GzipFile(fileobj=link, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
            info = tarfile.TarInfo("entry.py")
            info.type, info.linkname = tarfile.SYMTYPE, "/outside/target"
            tar.addfile(info)
        assert "unsupported member" in executor.execute(link.getvalue(), task_for("status"), {})["error"]
        assert executor.execute(b"not a tarball", task_for("status"), {})["ok"] is False
        assert executor.execute(make_bundle(ECHO), task_for("status"), {"../x": b""})["ok"] is False


HANG = """
import json, os, subprocess, sys, time
from pathlib import Path
call = Path(sys.argv[1])
child = subprocess.Popen(["sleep", "300"])  # same process group: must die with the entry
server = subprocess.Popen(["sleep", "300"], start_new_session=True)  # like the server session: must survive
(call / "pids.json").write_text(json.dumps({"child": child.pid, "server": server.pid}))
time.sleep(300)
"""


def test_executor_timeout_kills_the_group_but_not_the_server_session():
    with lab_root() as root:
        started = time.monotonic()
        result = executor.execute(make_bundle(HANG), task_for("status", run_id="hang", limit=2), {})
        pids = json.loads((root / "work/calls/hang/pids.json").read_text())
        try:
            assert result["ok"] is False and result["timed_out"] and "time limit" in result["error"]
            assert time.monotonic() - started < 20
            time.sleep(0.3)
            assert not pid_running(pids["child"]), "the entry's own children must be killed"
            assert pid_running(pids["server"]), "a process in another session must survive"
        finally:
            os.kill(pids["server"], signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError):
                os.kill(pids["child"], signal.SIGKILL)


def pid_running(pid):
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except (ProcessLookupError, OSError):
        return False


def test_snapshot_job_loading_and_key_check():
    with lab_root() as root:
        key = "0123456789abcdef"
        base = root / "data/snaps" / key
        (base / "files").mkdir(parents=True)
        (base / "bundle.tgz").write_bytes(b"B")
        (base / "task.json").write_text('{"op": "serve_start"}')
        (base / "files/patch.diff").write_bytes(b"P")
        assert executor.load_snap_job(key) == (b"B", {"op": "serve_start"}, {"patch.diff": b"P"})
        for bad in ("../etc", "short", "0123456789ABCDEF"):
            try:
                executor.load_snap_job(bad)
                raise AssertionError("a bad key must raise")
            except ValueError:
                pass


def test_app_help_needs_no_modal():
    done = subprocess.run([sys.executable, "-I", str(LAB / "app.py"), "--help"], capture_output=True, text=True, check=False)
    assert done.returncode == 0 and "modal deploy" in done.stdout


class FakeModal:
    """Just enough of the Modal SDK to see which entry a call goes to, with which options."""

    def __init__(self):
        self.log = []
        log = self.log

        class Method:
            def remote(self, *args):
                log.append(("remote", args[1]["op"], sorted(args[2])))
                return {"ok": True, "stock_hash": "x", "total_seconds": 1}

        class Handle:
            def __init__(self, name, **params):
                self.name, self.run = name, Method()
                log.append(("instance", name, params))

            def with_options(self, **kw):
                log.append(("with_options", self.name, kw))
                return self

            def __call__(self, **params):
                return Handle(self.name, **params)

            remote = Method().remote

        class Upload:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def put_file(self, data, path):
                log.append(("put_file", path, len(data.getvalue())))

        self.Function = types.SimpleNamespace(from_name=lambda app, name: Handle(name))
        self.Cls = types.SimpleNamespace(from_name=lambda app, name: Handle(name))
        self.Secret = types.SimpleNamespace(from_name=lambda name: f"secret:{name}")
        self.Volume = types.SimpleNamespace(from_name=lambda name: types.SimpleNamespace(batch_upload=lambda force: Upload()))


def test_client_routes_calls_with_the_right_options():
    import server

    fake, saved_out, saved_modal, saved_save = FakeModal(), lab.OUT, sys.modules.get("modal"), lab.save
    tasks = []
    lab.save = lambda task, result: (tasks.append(task), saved_save(task, result))
    sys.modules["modal"] = types.SimpleNamespace(**{k: getattr(fake, k) for k in ("Function", "Cls", "Secret", "Volume")})
    try:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            lab.OUT = Path(tmp)
            assert lab.main(["run", "--gpus", "2", "--yes", "--keep", "120", "--limit", "600"]) == 0
            assert ("with_options", "Rig", {"gpu": "H200:2", "scaledown_window": 120, "timeout": 720}) in fake.log
            assert lab.main(["prep", "--hf-secret", "tok"]) == 0
            assert ("with_options", "cpu", {"timeout": 3720, "secrets": ["secret:tok"]}) in fake.log
            assert lab.main(["run", "--gpus", "1", "--yes", "--snap"]) == 0
            key = next(p for p in fake.log if p[0] == "instance" and p[1] == "SoloSnap" and p[2])[2]["key"]
            uploads = [e[1] for e in fake.log if e[0] == "put_file"]
            assert uploads == [f"/snaps/{key}/bundle.tgz", f"/snaps/{key}/task.json", f"/snaps/{key}/files/flags"]
            task = tasks[-1]
            code_sha = spec.server_code_sha(lab.bundle_members())
            assert key == server.key_of({**task, "server_code_sha": code_sha})  # the key the entry will compute
            assert lab.main(["run", "--gpus", "2", "--snap", "--yes"]) == 1  # snapshots are 1 GPU only
            assert (Path(tmp) / task["run_id"] / "result.json").exists()
    finally:
        lab.OUT, lab.save = saved_out, saved_save
        sys.modules.pop("modal", None)
        if saved_modal is not None:
            sys.modules["modal"] = saved_modal


def main():
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}\n{traceback.format_exc()}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
