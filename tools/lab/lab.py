"""Client of the lab app (tools/lab/README.md). Run it with Modal's python; --help and --dry never need the SDK.

    lab.py check PATCH [--remote]            local rules first (free, offline), then optionally the CPU function
    lab.py prep [--weights dummy|real]       model files on the data volume (CPU)
    lab.py run [PATCH] [--gpus 1|2] ...      serve the patch (stock without PATCH) and load it; GPU: needs --yes
    lab.py exec SCRIPT [--gpus 0|1|2|8]      run a script with the patched tree on PYTHONPATH
    lab.py status | stop                     containers of the app (through the `modal container` CLI)
"""

import argparse
import gzip
import importlib
import io
import json
import shlex
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REMOTE = HERE / "remote"
OUT = ROOT / "work/out_lab"
STOCK_PIN = ROOT / "work/out_ab/stock_pin/python"
sys.path.insert(0, str(HERE))
import spec


def remote_module(name):
    """Import tools/lab/remote/<name>.py without leaving that directory on sys.path."""
    sys.path.insert(0, str(REMOTE))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(REMOTE))


def bundle_members():
    """{bundle path: bytes}: tools/lab/remote/** at the root plus spec.py; no caches or tests."""
    skip = ("__pycache__", "tests")
    paths = {p.relative_to(REMOTE).as_posix(): p for p in REMOTE.rglob("*") if p.is_file() and not set(skip) & set(p.parts)}
    paths["spec.py"] = HERE / "spec.py"
    return {name: path.read_bytes() for name, path in paths.items() if not name.endswith(".pyc")}


def build_bundle(members=None):
    """Deterministic tar.gz of the bundle members: sorted, mtime 0."""
    members = bundle_members() if members is None else members
    raw = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=9) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tar,
    ):
        for name in sorted(members):
            data = members[name]
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            tar.addfile(info, io.BytesIO(data))
    return raw.getvalue()


def opt(args, name, default=None):
    value = getattr(args, name, None)
    return default if value is None else value


def request(args, op, patch=None, script=None):
    """(bundle, task, files, gpus) for one call."""
    members = bundle_members()
    bundle = build_bundle(members)
    data = None if patch in (None, "stock") else Path(patch).read_bytes()
    patch_sha = spec.sha(data) if data is not None else spec.STOCK
    layers = opt(args, "layers", "8")
    flags_text = (ROOT / "flags").read_text()
    extra = [token for text in opt(args, "flag", []) for token in shlex.split(text)]
    server = spec.ServerSpec(
        live=min(opt(args, "gpus", 1) or 1, 2),  # exec on 8 GPUs runs no server: the spec is unused there
        layers=None if layers == "all" else int(layers),
        weights=opt(args, "weights", "dummy"),
        hicache_gb=opt(args, "hicache_gb", spec.ServerSpec.hicache_gb),
        flags_text=flags_text,
        extra_flags=extra,
        env=dict(item.split("=", 1) for item in opt(args, "server_env", [])),  # e.g. a host-portable CuTe AOT cache dir
    )
    workload_args = {"users": [int(u) for u in args.users.split(",")]} if opt(args, "users") else {}
    workload_args.update({k: v for k in ("turns", "first_tokens", "turn_tokens", "max_new_tokens", "api") if (v := opt(args, k)) is not None})
    profile = [p for p in opt(args, "profile", "").split(",") if p]
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + patch_sha[:8]
    task = spec.make_task(
        op, run_id=run_id, limit=opt(args, "limit", 3600), patch_sha=patch_sha, server=server,
        workload=spec.WorkloadSpec(**workload_args), baseline=opt(args, "baseline", "none"), profile=profile,
        keep=opt(args, "keep", 300) > 0, args={"keep_seconds": opt(args, "keep", 300)},
    )  # fmt: skip
    task["server_code_sha"] = spec.server_code_sha(members)
    files = {}
    if data is not None:
        files["patch.diff"] = data
    files["flags"] = flags_text.encode()
    if "step" in profile:
        files["step_timing.diff"] = (ROOT / "patches/step_timing.diff").read_bytes()
    if script:
        files["script.py"] = Path(script).read_bytes()
        for extra_file in opt(args, "file", []):  # helper modules and data, placed next to the script
            files[Path(extra_file).name] = Path(extra_file).read_bytes()
        task["exec_args"] = shlex.split(opt(args, "args", ""))
        task["exec_env"] = dict(item.split("=", 1) for item in opt(args, "env", []))
    return bundle, task, files, opt(args, "gpus", 0) if op in ("run", "exec") else 0


def proceed(args, bundle, task, files, gpus):
    """Print the plan and the cost bound; True when the call may go out (never with --dry, GPU only with --yes)."""
    server, load = task["server"], task["workload"]
    cost = spec.cost_bound(gpus, task["limit"])
    print(f"op={task['op']} run_id={task['run_id']} patch={task['patch_sha'][:12]} bundle={spec.sha(bundle)[:12]}")
    if gpus or task["op"] == "run":
        print(f"server: live={server['live']} layers={server['layers']} weights={server['weights']} extra={server['extra_flags']}")
        print(f"load: users={load['users']} turns={load['turns']} api={load['api']} baseline={task['baseline']} profile={task['profile']}")
    print(f"files: { {k: len(v) for k, v in files.items()} }  limit={task['limit']}s  gpus={gpus}  cost bound=${cost:.2f}")
    if args.dry:
        print(json.dumps(task, indent=1))
        return False
    if gpus and not args.yes:
        print("not launched: add --yes to start a GPU container")
        return False
    return True


def secrets(args):
    import modal

    return [modal.Secret.from_name(args.hf_secret)] if opt(args, "hf_secret") else []


def upload_snap(bundle, task, files, key):
    import modal

    prefix = f"/snaps/{key}"
    with modal.Volume.from_name(spec.DATA_VOLUME).batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(bundle), f"{prefix}/bundle.tgz")
        batch.put_file(io.BytesIO(json.dumps({**task, "op": "serve_start"}).encode()), f"{prefix}/task.json")
        for name, data in files.items():
            batch.put_file(io.BytesIO(data), f"{prefix}/files/{name}")


def call(args, bundle, task, files, gpus):
    """Send the call. CPU: the `cpu` function. GPU: Rig on 1 or 2 GPUs, Rig8 on 8 (exec only), or SoloSnap with --snap."""
    import modal

    window, timeout = min(max(opt(args, "keep", 300), 2), 3600), task["limit"] + 120
    if gpus == 0:
        options = {"secrets": secrets(args)} if opt(args, "hf_secret") else {}
        fn = modal.Function.from_name(spec.APP_NAME, "cpu").with_options(timeout=timeout, **options)
        return fn.remote(bundle, task, files)
    if opt(args, "snap") and task["op"] == "exec":
        task["op"] = "exec" if opt(args, "subproc") else "exec_inproc"
        return modal.Cls.from_name(spec.APP_NAME, "GpuExec")().run.remote(bundle, task, files)
    if opt(args, "snap"):
        key = spec.server_key(task["server_code_sha"], task["patch_sha"], spec.ServerSpec(**task["server"]))
        upload_snap(bundle, task, files, key)
        cls = modal.Cls.from_name(spec.APP_NAME, "SoloSnap").with_options(scaledown_window=window, timeout=timeout)
        return cls(key=key).run.remote(bundle, task, files)
    if gpus == 8:
        return modal.Cls.from_name(spec.APP_NAME, "Rig8").with_options(scaledown_window=window, timeout=timeout)().run.remote(bundle, task, files)
    kind = opt(args, "gpu_type", "H200")  # e.g. "H100!" (SXM, no H200 upgrade) when no H200 is free; another container pool
    cls = modal.Cls.from_name(spec.APP_NAME, "Rig").with_options(gpu=kind if gpus == 1 else f"{kind}:2", scaledown_window=window, timeout=timeout)
    return cls().run.remote(bundle, task, files)


def summarize(task, result):
    print(f"\nok: {result.get('ok')}   ({result.get('total_seconds')} s in the container, exit code {result.get('returncode')})")
    if result.get("output_tail"):
        print(f"--- script output (tail)\n{result['output_tail']}")
    if not result.get("ok"):
        print(f"error: {result.get('error')}")
        for key in ("traceback", "stderr_tail"):
            if result.get(key):
                print(f"--- {key}\n{result[key][-1500:]}")
    comparison = result.get("comparison") or {}
    for key, value in comparison.items():
        if isinstance(value, (bool, int, float, str)):
            print(f"comparison {key}: {value}")
    for load in comparison.get("loads", []):
        ratios = {k: round(v, 3) for k, v in load["ratios_patch_over_stock"].items() if v is not None}
        print(f"load users={load['users']}: tokens_equal={load['tokens_equal']} ratios patch/stock={ratios}")
    for key in ("startup", "stock_startup"):
        if result.get(key):
            print(f"{key}: {result[key]}")
    if result.get("stock_hash"):
        local = remote_module("tree").manifest_hash(STOCK_PIN)
        print(f"stock tree hash matches the local pin: {local == result['stock_hash']}")
    for warning in result.get("warnings", []):
        print(f"warning: {warning}")
    if result.get("artifact_dir"):
        print(f"artifacts: {result['artifact_dir']} on {spec.DATA_VOLUME} ({len(result.get('artifacts', []))} files)")


def save(task, result):
    out = OUT / task["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    (out / "task.json").write_text(json.dumps(task, indent=1))
    print(f"saved: {out / 'result.json'}")


def launch(args, op, patch=None, script=None):
    bundle, task, files, gpus = request(args, op, patch, script)
    if op == "run" and opt(args, "snap") and (gpus != 1 or task["baseline"] != "none"):
        print("note: --snap needs --gpus 1; a baseline other than none replaces the snapshotted server inside the container")
        if gpus != 1:
            return 1
    if not proceed(args, bundle, task, files, gpus):
        return 0 if args.dry else 2
    result = call(args, bundle, task, files, gpus)
    save(task, result)
    summarize(task, result)
    return 0 if result.get("ok") else 1


def cmd_check(args):
    checks = remote_module("checks")
    diff = Path(args.patch).read_bytes()
    problems = checks.static_problems(diff)
    if not problems:
        touched, problems = checks.scratch_apply(diff, STOCK_PIN)
        print(f"touched files: {touched}")
    if problems:
        print("check failed:\n  " + "\n  ".join(problems))
        return 1
    print("local checks passed (size, line length, paths, applies to the stock pin, compiles)")
    return launch(args, "check", args.patch) if args.remote else 0


def containers():
    done = subprocess.run([sys.executable, "-m", "modal", "container", "list", "--json"], capture_output=True, text=True, check=False)
    if done.returncode:
        raise SystemExit(f"modal container list failed: {done.stderr.strip()[-500:]}")
    return [row for row in json.loads(done.stdout) if row.get("App Name") == spec.APP_NAME]


def cmd_status(args):
    rows = containers()
    print("\n".join(f"{r.get('Container ID')}  started {r.get('Start Time')}" for r in rows) or "no running container of the app")
    print("(the server session inside a container is not queried: that would start a container)")
    return 0


def cmd_stop(args):
    """Modal has no Python call that stops a container; `modal container stop` is the supported way (SIGINT -> @modal.exit)."""
    rows, live = containers(), args.yes and not args.dry
    for row in rows:
        print(("stopping " if live else "would stop ") + row["Container ID"])
        if live:
            subprocess.run([sys.executable, "-m", "modal", "container", "stop", "--yes", row["Container ID"]], check=False)
    if rows and not args.yes:
        print("add --yes to stop them (running calls are cancelled; the exit hook stops the server)")
    return 0


def parser():
    top = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = top.add_subparsers(dest="command", required=True)

    def add(name, **kw):
        p = sub.add_parser(name, **kw)
        p.add_argument("--dry", action="store_true", help="print the task, never contact Modal")
        p.add_argument("--yes", action="store_true", help="confirm a GPU launch (or a stop)")
        return p

    p = add("check", help="check a patch")
    p.add_argument("patch")
    p.add_argument("--remote", action="store_true", help="also run the CPU checks in the judge image")
    p.add_argument("--limit", type=int, default=900)
    p = add("prep", help="download model files")
    p.add_argument("--weights", choices=("dummy", "real"), default="dummy")
    p.add_argument("--hf-secret", metavar="NAME", help="name of a Modal secret holding HF_TOKEN")
    p.add_argument("--limit", type=int, default=3600)
    p = add("run", help="serve and load a patch")
    p.add_argument("patch", nargs="?", default="stock", help="patch.diff, or stock (default)")
    p.add_argument("--gpus", type=int, choices=(1, 2), default=1)
    p.add_argument("--layers", default="8", help="N (4..62) or all")
    p.add_argument("--weights", choices=("dummy", "real"), default="dummy")
    p.add_argument("--users", default="1", help="comma-separated loads, e.g. 1,4")
    p.add_argument("--turns", type=int)
    p.add_argument("--first-tokens", type=int, dest="first_tokens")
    p.add_argument("--turn-tokens", type=int, dest="turn_tokens", help="prompt tokens added per later turn (judge: 753)")
    p.add_argument("--max-new-tokens", type=int, dest="max_new_tokens", help="output tokens per turn (judge: about 220)")
    p.add_argument("--hicache-gb", type=int, dest="hicache_gb", help="HiCache host pool, GB (judge: 160; default 8)")
    p.add_argument("--api", choices=("chat", "generate"))
    p.add_argument("--baseline", choices=("none", "fresh", "cached"), default="none")
    p.add_argument("--profile", default="", help="comma-separated: " + ",".join(spec.PROFILES))
    p.add_argument("--snap", action="store_true", help="1 GPU: serve from a GPU snapshot (SoloSnap)")
    p.add_argument("--gpu-type", dest="gpu_type", default="H200", help="without --snap: Modal GPU type, e.g. H100! (default H200)")
    p.add_argument("--server-env", dest="server_env", action="append", default=[], metavar="K=V", help="environment of the launched servers (repeatable)")
    p.add_argument("--keep", type=int, default=2, help="seconds the container stays up after the call (idle GPU time is billed; default 2)")
    p.add_argument("--limit", type=int, default=1200, help="hard limit of the call, seconds (the cost bound follows it)")
    p.add_argument("--flag", action="append", default=[], help='extra server flags, e.g. --flag "--hicache-size 4"')
    p = add("exec", help="run a script")
    p.add_argument("script")
    p.add_argument("--gpus", type=int, choices=(0, 1, 2, 8), default=0)
    p.add_argument("--patch", default="stock")
    p.add_argument("--keep", type=int, default=2, help="seconds the container stays up after the call (default 2)")
    p.add_argument("--snap", action="store_true", help="1 GPU: run in the process restored from the GPU snapshot (GpuExec)")
    p.add_argument("--subproc", action="store_true", help="with --snap: run the script in a fresh child process (CUPTI, ncu)")
    p.add_argument("--gpu-type", dest="gpu_type", default="H200", help="without --snap: Modal GPU type of the 1/2-GPU rig, e.g. H100! (default H200)")
    p.add_argument("--limit", type=int, default=900)
    p.add_argument("--file", action="append", default=[], help="a file to place next to the script (repeatable)")
    p.add_argument("--args", default="", help="arguments of the script, one quoted string")
    p.add_argument("--env", action="append", default=[], metavar="K=V", help="environment of the script (repeatable)")
    p.add_argument("--save", help="local file for the script's result.json (it writes to $LAB_RESULT)")
    add("status", help="running containers of the app")
    add("stop", help="stop the running containers of the app")
    return top


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "check":
        return cmd_check(args)
    if args.command == "prep":
        return launch(args, "prep")
    if args.command == "run":
        return launch(args, "run", args.patch)
    if args.command == "exec":
        return launch(args, "exec", args.patch, args.script)
    return {"status": cmd_status, "stop": cmd_stop}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
