"""Run specification shared by the client (lab.py), the executor (app.py) and the bundle (remote/).

Standard library only: it is imported on the user's machine, in the deployed executor and inside the bundle.
"""

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

APP_NAME = "okc-serve-lab"
JUDGE_IMAGE = "lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"
H200_USD_PER_S = 0.001261  # modal.com/pricing, read 2026-11-16
OPS = ("check", "prep", "run", "stop", "status", "serve_start", "serve_verify", "exec", "exec_inproc")
PROFILES = ("timing", "gpu_mem", "pyspy", "step", "nsys")
STOCK = "stock"  # patch_sha of the unpatched tree
TARGET_REPO = "meta-models/Muse-Spark-Open-816B-A42B-NVFP4"  # RULES.md
DRAFT_REPO = "RadixArk/Muse-Spark-Open-DFlash2"
CACHE_VOLUME, DATA_VOLUME = "okc-lab-cache", "okc-lab-data"
PORT = 30000
SERVER_CODE = ("spec.py", "server.py", "tree.py")  # with sim/**: the bundle files that shape a running server

# Flags the judge always sets (RULES.md, "Running it yourself"); the `flags` file holds the editable ones.
FIXED_FLAGS = (
    "--quantization modelopt_fp4 --context-length 131072 --enable-cache-report "
    "--incremental-streaming-output --max-running-requests 32 --cuda-graph-max-bs-decode 32"
).split()
FIXED_ENV = {"SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1", "SGLANG_TIMEOUT_KEEP_ALIVE": "1800"}


def root(name):
    """Container paths; OKC_LAB_ROOT moves all of them under one directory for local tests."""
    base = os.environ.get("OKC_LAB_ROOT")
    paths = {"stock": "/opt/stock/python", "work": "/var/lab", "cache": "/cache", "data": "/data"}
    return Path(base) / name if base else Path(paths[name])


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def digest(obj):
    """Stable short hash of a JSON-serialisable object."""
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":")))[:16]


@dataclass
class ServerSpec:
    live: int = 1  # live ranks of the 8: 1 or 2 (one GPU each)
    tp: int = 8  # sharding width, as on the judge
    layers: int | None = 8  # first N target layers; None = all 62
    weights: str = "dummy"  # "dummy" (--load-format dummy) or "real" (checkpoint under /data/models)
    hicache_gb: int = 8  # judge: 160 (about 190 GB of pinned host memory per rank)
    flags_text: str = ""  # contents of the repo's `flags` file
    extra_flags: list[str] = field(default_factory=list)  # appended last, so they win
    env: dict[str, str] = field(default_factory=dict)

    def check(self):
        if self.live not in (1, 2) or self.tp != 8:
            raise ValueError("live must be 1 or 2 and tp must be 8")
        if self.layers is not None and not 4 <= self.layers <= 62:
            raise ValueError("layers must be between 4 and 62 (DFLASH needs at least 4), or None")
        if self.weights not in ("dummy", "real"):
            raise ValueError("weights must be dummy or real")


@dataclass
class WorkloadSpec:
    users: list[int] = field(default_factory=lambda: [1])  # one load per entry, run in order
    turns: int = 3  # judge: 13
    first_tokens: int = 74160
    turn_tokens: int = 753
    max_new_tokens: int = 220
    api: str = "chat"  # "chat" (/v1/chat/completions) or "generate" (/generate with input_ids)
    seed: int = 1234

    def check(self):
        if not self.users or min(self.users) < 1 or max(self.users) > 32:
            raise ValueError("users must be between 1 and 32")
        if self.api not in ("chat", "generate"):
            raise ValueError("api must be chat or generate")


def server_code_sha(members):
    """Hash of the bundle files that shape a running server ({bundle path: bytes}).

    Editing the load generator, the comparison or the profilers keeps a warm server and its snapshot.
    """
    picked = sorted(name for name in members if name in SERVER_CODE or name.startswith("sim/"))
    return sha(b"".join(name.encode() + b"\0" + members[name] + b"\0" for name in picked))


def server_key(code_sha, patch_sha, server):
    """Identity of a running server: same key = the session can be reused."""
    return digest({"code": code_sha, "patch": patch_sha, "server": asdict(server)})


def stock_result_key(server, workload):
    """Identity of a cached stock result (independent of the harness bundle)."""
    return digest({"server": asdict(server), "workload": asdict(workload)})


def make_task(op, *, run_id, limit, patch_sha=STOCK, server=None, workload=None, baseline="none", profile=(), keep=True, args=None):
    """The dict sent to remote/entry.py. `files` (patch.diff, flags, ...) travel next to it."""
    if op not in OPS:
        raise ValueError(f"unknown op {op!r}")
    if baseline not in ("none", "fresh", "cached"):
        raise ValueError("baseline must be none, fresh or cached")
    unknown = set(profile) - set(PROFILES)
    if unknown:
        raise ValueError(f"unknown profile(s): {sorted(unknown)}")
    server, workload = server or ServerSpec(), workload or WorkloadSpec()
    server.check()
    workload.check()
    return {
        "op": op,
        "run_id": run_id,
        "limit": int(limit),
        "patch_sha": patch_sha,
        "server": asdict(server),
        "workload": asdict(workload),
        "baseline": baseline,
        "profile": sorted(set(profile) | {"timing"}),
        "keep": bool(keep),
        "args": args or {},
    }


def cost_bound(gpus, limit_s, cpu=8, memory_gib=64):
    """Upper bound in USD of one call that runs until its limit."""
    return limit_s * (gpus * H200_USD_PER_S + cpu * 0.0000131 + memory_gib * 0.00000222)
