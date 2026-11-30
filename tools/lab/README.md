# lab: one Modal app to test serving patches on 1 or 2 H200

Status: this file was written before the rig's first runs and the "to verify" marks below are from that time; METHOD.md at
the repository root says what the rig was used for and how far it was trusted.

Paths such as `work/out_ab/stock_pin/python` in this directory (the app image, the tests) name a checkout of the `python/`
directory of SGLang at commit `297e54fd` (for example from `git archive 297e54fd python`) placed there; it is not included.

## What it is for

- Send a patch (`patch.diff`) to an already deployed app and get results back, without redeploying.
- Exercise the whole request path of the real server: HTTP request, tokenizer, scheduler, chunked prefill, DFLASH
  draft and verify, detokenizer, streamed response. The server is started with `python -m sglang.launch_server`
  through the real loader (`device_loading_context`, `process_weights_after_loading`), not by calling layers directly.
- Use at most 2 GPUs. Anything that needs no GPU runs locally or on a CPU function.
- Optional profiling of a run.

## The trade-off of 2 GPUs instead of 8

The model needs about 70 GB of weights per GPU on 8 GPUs, so the whole model cannot be loaded on 2 H200. The rig runs
a **rank subset**: the model is sharded exactly as rank r of TP8/EP8 (same tensor shapes per GPU as the judge: 16 Q
heads, 2 KV heads, 32 local experts), but only rank 0 (1 GPU) or ranks 0-1 (2 GPUs) exist.

| | Rank subset (this rig) | Judge (8 ranks) |
|---|---|---|
| Per-GPU kernel shapes, per-GPU memory, loader path, CUDA graphs, scheduler, HTTP path | same | same |
| All-reduce | identity (1 rank) or NCCL over 2 ranks | custom all-reduce over 8 |
| `post_expert_proj` | full GEMM on the rank | probably a 1/8 GEMM plus a multicast gather (`muse_spark.py:731,746`) |
| Outputs | not the model's (the other ranks' partial sums are missing) | the model's |
| DFLASH acceptance, expert routing statistics | not the judge's | real |

Consequences:
- **Lossless check**: patch and stock run in the same rig must give the same tokens. Valid for the code a rank runs.
  It does not prove equality on the real model.
- **Speed**: patch/stock ratios for per-GPU work are informative; absolute tokens/s and communication cost are not
  the judge's. Calibrate once against scored runs (`patches/01` to `patches/04`) before trusting a
  ratio. To verify.
- **Memory**: weight memory, KV capacity and the peak per GPU go through the real loader, at full depth with real
  weights only.
- The final word stays `okc serve check`.

Two more knobs cut the cost of a run:
- `layers`: load only the first N of 62 layers. N >= 4 (DFLASH), and the first N layers must hold both attention
  kinds (full and sliding). Startup and step time scale with N; the draft then taps other layers than in production.
- `weights`: `dummy` (random weights from `--load-format dummy`, only config and tokenizer files needed; stock leaves
  the packed FP4 bytes uninitialised and rounds the FP8 scales to 0, so the plugin fills them, seeded: to verify on a
  GPU) or `real` (the checkpoint on the data volume; its size and access are not established).

## Pieces

    tools/lab/
      app.py        deployed once: Modal entries around the executor; knows nothing about patches or tests
      executor.py   the executor itself, plain Python (in the image next to spec.py, importable by local tests)
      lab.py        local client (run with Modal's python); refuses any GPU launch without --yes
      spec.py       run specification, defaults, hashing; stdlib only, shared by client and bundle
      remote/       the "bundle": tarred by the client and sent with every call, so it changes without a redeploy
        entry.py    main(task) -> result; dispatches on task["op"]
        tree.py     stock tree + diff -> patched tree in a scratch directory
        server.py   flags, launch, wait, stop; the server session
        sim/        SGLang plugin: rank subset and layer truncation, no edit of the tested tree
        loadgen.py  judge-like multi-turn load, per-turn TTFT and throughput
        compare.py  patch vs stock outputs
        profilers.py  profilers (not `profile.py`: that name would shadow the standard library's)
        checks.py   CPU checks of a patch
        prep.py     model files and workload preparation (CPU)
      tests/        local tests, CPU only

### What is deployed (and why it never needs a redeploy for a patch)

The image is the judge's image plus the stock tree at `/opt/stock/python`, `py-spy`, `spec.py` and `executor.py`.
It exposes one operation, `execute(bundle, task, files)`: unpack the bundle under `/var/lab/bundle/<sha>`, write
`files`, run the bundle's `entry.py` in a forked child (it inherits the modules imported before the snapshot; the
bundle's own modules replace the image's copies) with a time limit, return its JSON. Patch, harness code and options
all travel in the call (a 400 KB diff is far below the 2 MiB inline limit). A redeploy is needed only to change the
image, the resources or the snapshot settings.

| Entry | Resources | Snapshot | Used for |
|---|---|---|---|
| `cpu` (function) | 8 CPU | CPU snapshot (torch and friends imported) | `check`, `prep`, offline CuTe compiles into the cache volume |
| `Rig` (class) | `H200:2`, or `H200` through `with_options(gpu="H200")` | CPU snapshot (imports, stock tree staged) | runs on 1 or 2 GPUs, warm between calls |
| `SoloSnap` (class, parameter `key`) | `H200` | GPU snapshot (alpha) of a started, warmed server | a server reused many times: stock baseline, a patch being profiled |

Volumes: `okc-lab-cache` at `/cache` (JIT caches: `SGLANG_CACHE_DIR`, `SGLANG_JIT_CACHE_DIR`, Triton, CuTe AOT) and
`okc-lab-data` at `/data` (`models/`, `snaps/<key>/`, `runs/<run_id>/`). New volumes: no existing volume is touched.

### Snapshots: what they buy here

- A GPU snapshot does not speed up reading weights; it skips imports, JIT, weight post-processing and CUDA graph
  capture (about 230 of the 283 s of a judge startup are not weight reads). To verify on H200, and with the
  scheduler as a child process holding CUDA.
- `SoloSnap(key=...)` reads `/data/snaps/<key>/{bundle.tgz,task.json,files/}` in its `snap=True` hook, starts and
  warms that server, and is snapshotted. One key = one (bundle, patch, server spec). Whether Modal keeps one
  snapshot per parameter value is not established, so the `snap=False` hook checks that the restored server is alive
  and belongs to `key`, and restarts it cold otherwise.
- With 2 GPUs only the CPU snapshot is possible, and the server lives in child processes, so it saves the executor's
  imports and staging, not the server's startup. The savings on 2 GPUs come from: a warm container reused between
  calls, JIT caches on the volume, fewer layers, a small HiCache host pool, and cached stock results.

### Server session

`server.py` starts the server in its own process session and records `/var/lab/session.json`
(`key`, `pid`, `port`, `log`). A later call with the same server key reuses it; a different key stops it first.
The key covers the patch, the server spec and the bundle files that shape a server (`spec.py`, `server.py`,
`tree.py`, `sim/`): editing the load generator or a profiler keeps the warm server. A new server gets one small
request before any measurement. Startup fails fast if the plugin's log line is missing (without the plugin the
server would wait for 8 ranks).
The container stays warm for `--keep` seconds after a call (`with_options(scaledown_window=...)`); `lab.py stop`
ends it (through `modal container stop`; the SDK has no Python call for it). Every call has a hard limit; on timeout the child's process group is killed (never `pkill -f`).

### Rank subset and truncation (`remote/sim`)

A plugin discovered through the tree's own entry-point group `sglang.srt.plugins` (a `dist-info` directory on
`PYTHONPATH`), so it loads in the main process and in each spawned scheduler. Configured by `OKC_LAB_SIM` (JSON:
`live`, `tp`, `layers`). It:
- launches only the live ranks; initialises the process group with the live world size;
- keeps every `GroupCoordinator` at width 8 with the real `rank_in_group`, over groups that hold only live ranks;
- all-reduce: identity with 1 rank, a real reduce over the live ranks with 2; all-gather tiles to width 8;
  reduce-scatter takes the rank's chunk;
- disables the custom all-reduce, mscclpp, symmetric-memory gathers and the message-queue broadcaster; keeps pynccl
  only with 2 ranks (CUDA graphs need it); keeps the CPU-side barriers on the live group;
- fails the launch if a hook target is missing in the tree (stock would swallow the error and start 8 ranks);
- truncation: config override of `num_hidden_layers` and the per-layer lists, plus a filter on the checkpoint
  iterator for real weights.

Details, the list of call sites and what is unverified, by risk: `remote/sim/NOTES.md`. With 2 ranks only
temperature-0 requests are safe (each rank samples on its own).

### Workload and comparison

`loadgen.py` reproduces the judge's shape: `users` concurrent users, a first turn of `first_tokens` (74,160), then
`turn_tokens` (753) more per turn, `max_new_tokens` 220 (forced with `ignore_eos`), streaming, temperature 0, fixed
seed. The judge's client is not available: every assumption is listed under `choices` in the output. It records per turn:
TTFT, output tokens, tokens/s, cached tokens, and the output token ids. `compare.py` checks patch vs stock token ids
(exact) and reports timing ratios. A stock result is cached under `/data/runs/stock/<spec hash>.json`.

### Profiling (`--profile a,b`)

| Name | What | Needs |
|---|---|---|
| `timing` (always on) | startup timings and step logs parsed from the server log, loadgen latencies, `/metrics` | nothing |
| `gpu_mem` | `nvidia-smi` sampled every 0.5 s, peak per GPU | nothing |
| `pyspy` | `py-spy record` on scheduler rank 0 (CPU side of a step) | ptrace allowed in the container: to verify |
| `step` | `patches/step_timing.diff` applied on top of the patch, read with `tools/step_values.py` | its barrier and gather on the simulated group: to verify |
| `nsys` | `nsys profile` around the server, if the binary is in the image | to verify |

## Use

    M=~/.local/share/uv/tools/modal/bin
    $M/modal deploy tools/lab/app.py            # once; costs nothing until a call
    $M/python tools/lab/lab.py check patch.diff                 # local checks, then the CPU function
    $M/python tools/lab/lab.py prep --weights dummy             # CPU: config, tokenizer, workload
    $M/python tools/lab/lab.py run patch.diff --gpus 1 --layers 8 --users 1 --turns 3            # prints plan and cost bound
    $M/python tools/lab/lab.py run patch.diff --gpus 1 --layers 8 --users 1 --turns 3 --yes      # launches
    $M/python tools/lab/lab.py run patch.diff --gpus 2 --layers 8 --users 1,4 --baseline fresh --profile gpu_mem,pyspy --yes
    $M/python tools/lab/lab.py run patch.diff --gpus 1 --snap --yes     # server restored from its GPU snapshot
    $M/python tools/lab/lab.py stop

Cost bound printed before a launch: GPUs x limit x 0.001261 $/s (H200, modal.com/pricing read 2026-11-16) plus CPU
and memory.

## Tests (local, CPU, no Modal)

    python3 tools/lab/tests/test_plumbing.py        # client, executor, entry, tree, server session
    python3 tools/lab/tests/test_measure.py         # loadgen, compare, profilers against a fake server
    python3 tools/lab/tests/test_integration.py     # the real modules together, fake server only
    CUDA_VISIBLE_DEVICES= PYTHONPATH=work/out_ab/stock_pin/python:tools/lab/remote/sim/plugin:tools/lab/remote:tools/lab \
      work/.venv_cu13/bin/python -m unittest discover -s tools/lab/tests -p 'test_sim*.py'   # plugin, gloo groups

## First-deployment checklist (each item is unverified until done)

1. `check --remote` and `prep` on CPU: image imports, plugin discovery and hook resolution in the judge image, stock
   tree hash, access to the two Hugging Face repos, the draft's `target_layer_ids`.
2. `run --gpus 1 --layers 8 --weights dummy`, stock only, twice: the server starts under the rank subset, and two
   stock runs give identical tokens (if not, token equality cannot be used as the lossless test).
3. Same with `--gpus 2`: NCCL groups of 2 under width-8 coordinators, pynccl in CUDA graphs, no hang (use a short
   `--limit`: a hang is paid until the limit).
4. `--snap`: snapshot creation works on H200 with the scheduler child; restore time; the key guard.
5. Calibration: the three scored patches, ratio in the rig vs ratio on the judge.
6. `--profile pyspy,step,nsys`: which ones work in the container.
