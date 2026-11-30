"""The deployed lab app: a thin executor that knows nothing about patches or tests (see tools/lab/README.md).

Direct --help is local and imports no Modal SDK.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.epilog = "Deploy once with: ~/.local/share/uv/tools/modal/bin/modal deploy tools/lab/app.py; then use tools/lab/lab.py."
    parser.parse_args()
    raise SystemExit("Use the deploy command shown in --help.")

import json

import modal
import modal.experimental

sys.path[:0] = [str(HERE), "/opt/lab"]  # locally: next to this file; in the container: the copies made by the image
import executor
import spec

ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE  # the repo root (not needed inside the container)
CACHE_ENV = {
    "SGLANG_CACHE_DIR": "/cache/sglang",
    "SGLANG_JIT_CACHE_DIR": "/cache/sglang/jit",
    "SGLANG_CUTE_AOT_CACHE_DIR": "/cache/sglang/cute_aot",
    "TRITON_CACHE_DIR": "/cache/triton",
    "CUTE_DSL_CACHE_DIR": "/cache/cute",
    "TORCH_EXTENSIONS_DIR": "/cache/torch",
    "CUTE_DSL_ARCH": "sm_90a",
    "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "HF_HOME": "/data/hf",
}
IGNORE = ["**/__pycache__", "**/*.pyc"]

# The judge's image, the stock tree and the two shared modules. No patch and no harness code: those travel in each call.
image = (
    modal.Image.from_registry(spec.JUDGE_IMAGE)
    .pip_install("py-spy")
    .env(CACHE_ENV)
    .add_local_dir(str(ROOT / "work/out_ab/stock_pin/python"), "/opt/stock/python", copy=True, ignore=IGNORE)
    .add_local_file(str(HERE / "spec.py"), "/opt/lab/spec.py", copy=True)
    .add_local_file(str(HERE / "executor.py"), "/opt/lab/executor.py", copy=True)
)
app = modal.App(spec.APP_NAME, image=image)
cache = modal.Volume.from_name(spec.CACHE_VOLUME, create_if_missing=True, version=2)
data = modal.Volume.from_name(spec.DATA_VOLUME, create_if_missing=True, version=2)
executor.VOLUMES[:] = [cache, data]

# Imports captured by the memory snapshot of every container of this app (a module-level import runs before it).
# Only imports: nothing here may call torch.cuda or start a server.
if not modal.is_local():
    executor.preimport()

COMMON = dict(  # noqa: C408
    image=image,
    volumes={"/cache": cache, "/data": data},
    retries=0,
    max_containers=1,
    min_containers=0,
    scaledown_window=2,  # the client raises it per call (with_options)
    cpu=8,
    enable_memory_snapshot=True,
)
GPU_HOST = dict(memory=(65536, 262144), startup_timeout=1800, **COMMON)


@app.function(memory=32768, timeout=3600, startup_timeout=300, **COMMON)
def cpu(bundle: bytes, task: dict, files: dict) -> dict:
    """check, prep, CPU-only exec, and offline compiles into the cache volume."""
    return executor.execute(bundle, task, files)


@app.cls(gpu="H200:2", timeout=14400, **GPU_HOST)
class Rig:
    """Two H200; the client picks one with with_options(gpu="H200"). Warm between calls; the server lives in children."""

    @modal.enter(snap=True)
    def imports(self):
        self.preimported = executor.preimport()

    @modal.method()
    def run(self, bundle: bytes, task: dict, files: dict) -> dict:
        return executor.execute(bundle, task, files)

    @modal.exit()
    def shutdown(self):
        executor.stop_server()


@app.cls(gpu="H200:8", timeout=3600, **{**GPU_HOST, "cpu": 32})  # 8 ranks import torch and sglang at once
class Rig8:
    """Eight H200 for `exec` scripts that need a full TP8 group (no server: the model does not fit the lab's flags)."""

    @modal.enter(snap=True)
    def imports(self):
        self.preimported = executor.preimport()

    @modal.method()
    def run(self, bundle: bytes, task: dict, files: dict) -> dict:
        return executor.execute(bundle, task, files)


@app.cls(gpu="H200", timeout=1800, memory=32768, startup_timeout=900, experimental_options={"enable_gpu_snapshot": True}, **COMMON)
class GpuExec:
    """One H200 restored from a GPU snapshot of a warmed process (torch, a CUDA context, cuBLAS, Triton, CuTe DSL; no
    sglang module). A script runs IN this process against the patched tree; the container then scales down (2 s).
    Never called through with_options: other options would be another container pool with its own cold snapshot."""

    @modal.enter(snap=True)
    def warm(self):
        self.warmed = executor.warm_gpu()

    @modal.method()
    def run(self, bundle: bytes, task: dict, files: dict) -> dict:
        # A child process has its own CUDA context: the profilers (CUPTI) fail in the restored one.
        run = executor.execute if task.get("op") == "exec" else executor.execute_inproc
        result = run(bundle, task, files)
        result["warmed"] = self.warmed
        modal.experimental.stop_fetching_inputs()  # one call per container: its modules never reach the next call
        return json.loads(json.dumps(result, default=str))  # the client unpickles without torch


@app.cls(gpu="H200", timeout=7200, experimental_options={"enable_gpu_snapshot": True}, **GPU_HOST)
class SoloSnap:
    """One H200 and a GPU snapshot of a started, warmed server. One `key` = one (bundle, patch, server spec)."""

    key: str = modal.parameter()

    @modal.enter(snap=True)
    def start_server(self):
        executor.preimport()
        try:
            self.job = executor.load_snap_job(self.key)
            bundle, task, files = self.job
            self.started = executor.brief(executor.execute(bundle, {**task, "op": "serve_start"}, files))
        except Exception as exc:  # noqa: BLE001  (a raise here would fail the container start)
            self.job, self.started = None, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    @modal.enter(snap=False)
    def verify_server(self):
        """After a restore (and after a fresh start): the server must be alive and belong to this key, else restart cold."""
        self.verified = {"ok": False, "error": "no snapshot job"}
        if self.job:
            bundle, task, files = self.job
            self.verified = executor.brief(executor.execute(bundle, {**task, "op": "serve_verify"}, files))

    @modal.method()
    def run(self, bundle: bytes, task: dict, files: dict) -> dict:
        result = executor.execute(bundle, task, files)
        result["snap"] = {"start": self.started, "verify": self.verified}
        return result

    @modal.exit()
    def shutdown(self):
        executor.stop_server()
