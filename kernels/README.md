# Kernel-track kernels used as starting points

This is a frozen copy (taken 2026-11-12) of the author's own submission to the challenge's kernel track, the dense
projections. The serving patches in `../patches/` port and re-specialise parts of it for SGLang; the file here is an
input for that porting, not the shipped serving code. The shipped serving kernels are in the diffs
(`python/sglang/kernels/ops/...`).

The other kernel-track kernels the serving work started from (routed experts, decode layer, prefill layer) are mostly
other participants' public Apache-2.0 code and are not redistributed here; their contribution to the patches is credited
in `../NOTICE`.

The organizers' problem statements, reference implementations and the NVFP4 helper that sit next to each submission in
the original workspace are not redistributed here. The file starts with its `# okc: problem=...` line.

| Folder | File | Kernel-track result | Provenance |
|---|---|---|---|
| `bf16_proj/` | `submission_cute.py` | 3006.8 us, 1.607x vs the starter (qkv_gate, o, pooler, unpooler, router at m = 1..256) | own work (a bundle of its modules; module boundaries are marked by `# muse/<name>.py` comment rules) |


## Where they would plug into SGLang 297e54fd

All under `sglang/python/sglang/`, checked in the pinned source.

| Kernel | Call site |
|---|---|
| Dense projections (bf16_proj) | `srt/layers/quantization/unquant.py` `bf16_gemm_dispatch`, called from `srt/models/muse_spark.py` (pooler, unpooler) |
| Router | `srt/models/muse_spark.py` `router_gemv_cute` / `kernels/ops/gemm/muse_spark_router_gemm.py` |
| Routed experts (moe_w4a16) | `srt/layers/muse_spark/muse_spark_fp4_moe.py`: `_forward_marlin` -> `_marlin_expert_outputs` |
| Attention | `MuseSpark1xAttention` (`srt/models/muse_spark.py`) -> FA3 `forward_decode` / `forward_extend` in `srt/layers/attention/flashattention_backend.py` |
| Norms, routing glue | `kernels/ops/layernorm/muse_spark_*`, `kernels/ops/moe/muse_spark_routing*.py` |
| DFlash drafting | `srt/speculative/dflash_worker_v2.py`: `forward_batch_generation`, `_accept_block`, `_append_target_hidden_to_draft_kv_by_loc` |

Serving runs at TP 8 / EP 8: each GPU sees a shard (its 1/8 of the projections, its 32 local experts), so the per-GPU
shapes must be checked against the kernel problems' shapes before porting anything.
