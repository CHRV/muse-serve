# Muse Spark Open serving: patches for the Open Kernel Challenge serving track

This repository holds the work of one participant on the serving track of the Open Kernel Challenge: a patch to SGLang
that makes it serve Muse Spark Open faster on one 8xH200 node. Eight scored runs, from 12 to 19 November 2026, took the
score from 1.025x to 1.652x of stock SGLang. The patches, the author's kernel-track kernel they started from, and the measurement tooling are
here; the method, including how the work was split between the author and coding agents, is in [METHOD.md](METHOD.md).

## The problem

- **Model and stack.** Muse Spark Open 816B-A42B in NVFP4, served by SGLang v0.5.23 (commit `297e54fd`) on 8xH200 with
  TP 8 / EP 8 (256 experts, top-8, so 32 local experts per GPU), W4A16 routed experts through Marlin, FP8 KV cache, and
  DFlash speculative decoding (8 draft tokens per request).
- **Workload.** Multi-turn agentic coding conversations, greedy sampling, at 1, 4, 16 and 32 concurrent users. In the
  judge's runs a conversation is 13 turns: a first prompt of about 74k tokens, then about 753 new prompt tokens and about
  220 output tokens per turn.
- **What the submission is.** A patch to `python/sglang/` (at most 400 KB, readable source, no line over 400 characters,
  nothing under `srt/model_loader/`) plus optional launch flags.
- **Score.** At each load, the throughput (tokens/s per GPU) of the patched server read at stock's per-user speed on the
  same node, divided by stock's; the score is the geometric mean over the four loads, so stock is 1.00.
- **Constraints.**
  - Lossless: no lower precision, approximations or skipped work beyond what stock does; outputs must agree with
    stock's (the judge compares KL divergence and top-1 agreement on references) and every request returns exactly the
    tokens it asks for.
  - At most 2 GB more GPU memory per GPU than stock, at peak.
  - Time to first token at most 2x stock's at each load.
  - Written like an SGLang pull request: nothing special-cased to the challenge's workload or loads.
- **Budget.** One scored run (up to 90 minutes on a whole 8xH200 node) and three unscored 25-minute check runs per day.

## Results

Scores are the official output of `okc serve status`: each scored run's throughput against SGLang stock on the same node,
at equal per-user speed.

| Date (2026) | Job | Score |
|---|---|---|
| 12 Nov | `cba63fb62a27467f` | 1.025x |
| 13 Nov | `f7417e3f13e24ec4` | 1.095x |
| 14 Nov | `8bd580af3c484057` | 1.328x |
| 15 Nov | `3b0b0ad6d9fa42ed` | 1.389x |
| 16 Nov | `57a573b9de364c0f` | 1.431x |
| 17 Nov | `200f9134a4ef40b6` | 1.447x |
| 18 Nov | `e3f5ba4c23d24f7c` | 1.505x |
| 19 Nov | `b8201ec096824159` | 1.652x (final) |

Per load, from the same output: the 18 Nov run scored 1.591 / 1.467 / 1.488 / 1.476 at 1 / 4 / 16 / 32 users, and the final
run 1.671 / 1.619 / 1.665 / 1.655. The final run passed the judge's correctness checks (KL divergence 0.048 at prefill
against a limit of 0.11, 0.014 at decode against 0.035), used no extra GPU memory over stock, and raised the full-attention
KV capacity from 1.89 M to 2.94 M tokens. No leaderboard rank is claimed here.

## What each version added

Each patch in `patches/` is the complete patch of that scored run against the pinned SGLang commit (not an increment
over the previous file). The file `patches/SHA256SUMS` lists their hashes: those of patches 01 to 05 match the patch hashes in the judge's run
records, those of 06 to 08 match hashes written in the author's notes at submission time. All eight apply cleanly with
`git apply --check` to the pinned tree.

| Patch | Score | What it added over the previous one |
|---|---|---|
| `01-tiles` | 1.025x | A 13-line change to the Marlin tile choice: under EP8 on SM90, cap the token tile at 16 (up to 256 tokens) or 32 (up to 512) where stock over-pads sparse local routes. The tile values come from a public patch (see NOTICE); it served to calibrate the loop. |
| `02-expert-kernel-A` | 1.095x | Kernel A: a CuTe DSL grouped kernel for the W4A16 experts on Hopper (WGMMA, NVFP4 weights dequantised to BF16, FP32 accumulation, post-expert norm and weighted sum fused) in place of Marlin on eligible layers. Weights repacked once at load; each layer falls back to Marlin if preparation fails. Prefill batches were processed in 384-token slices, and on a layer bench at 16k tokens it was not faster than Marlin (stock/A speed 0.61x to 0.98x depending on the routing), which is why C2 followed. Adapted from a public kernel (see NOTICE). |
| `03-prefill-experts-C2` | 1.328x | C2: a persistent grouped CuTe DSL kernel for the experts at prefill (2048 tokens and up), as ranges, plan, gather, experts and combine kernels. The top-8 slots are processed in order so the FP32 sum keeps stock's order of slots. At 16 users the p90 time to first token of later turns (1.52 s) was over 2x stock's, so the judge flagged that point (the 13 Nov run had the same problem at 1.04 s). |
| `04-load-memory-fix` | 1.389x | One `torch.cuda.empty_cache()` moved to before each layer's expert-weight conversion, so allocator fragmentation (modelled at about 13.8 GiB) is returned before the converted copies are allocated. Later-turn p90 TTFT at 16 users went from 1.52 s to 0.28 s between the two runs; the notes attribute this to the recovered KV capacity but did not isolate it. |
| `05-run57` | 1.431x | Several parts merged: an SM90 router in CuTe DSL (same split-BF16 arithmetic as stock, different reduction order); CuTe GEMV / WGMMA dense projections (qkv, o, pooler, unpooler) in place of cuBLAS at the measured shapes; the fused QK-norm, RoPE and FP8 KV store that stock only used with another attention backend, enabled for FA3; C2 changes (a wide 129 to 256-row tile, and a per-token combine kernel in place of the per-pass one). Pooler sharding is present but off. |
| `06-E` | 1.447x | Programmatic dependent launch (PDL) on the CuTe kernels, with weight loads issued before the wait; a faster pre-expert RMSNorm with the same FP32 reduction; the SM90 router capped at 32 tokens with shared-memory padding; a CuTe DSL split-KV attention for target verify on full-attention layers when at least 3 requests are batched (FA3's split heuristic degrades at some batch sizes); a persistent C2 combine; a wider pooler GEMV layout. |
| `07-v1` | 1.505x | C2 in one pass when `top-k x tokens` fits the scratch budget (5 kernels instead of 17 for 2k to 4k tokens); a fast path for the HTTP `/generate` input check (about 24 ms to 4 ms per 80k-token request); pooler computed as 1/8 column slices plus an NCCL all-gather for prefill chunks of 8192 tokens and more (bit-identical to the full GEMM, tested on 2 ranks). |
| `08-final` | 1.652x | Router logits in one GEMM at prefill (hi and lo BF16 weights stacked); C2 combine, tile-width and gather refinements; kernel A in one launch up to 768 tokens (a 753-token later turn is one launch instead of two, -50 us per layer on a layer bench); freeing of sliding-window KV slots outside the 2,048-token window, as other hybrid-SWA models do; FA3 verify scheduler metadata computed once per step. Run with the extra launch flag `--swa-full-tokens-ratio 0.3` (`patches/final-extra-flag`), which moves KV budget from sliding to full-attention slots. |

`patches/flags` is the judge's launch-flag file the runs started from.

To inspect a version: check out SGLang at `297e54fd`, then `git apply patches/08-final-1.652x.diff` from the repository
root. Running it needs the judge's image and an 8xH200 node.

## Repository layout

| Path | Content |
|---|---|
| `patches/` | The eight scored patches, the flags file, the flag added for the final run, `SHA256SUMS`. |
| `kernels/` | The author's kernel-track submission for the dense projections (1.607x), which the serving projection kernels were ported from, with a map of where the kernels plug into SGLang. |
| `tools/lab/` | The Modal test rig: a patch is applied to the pinned tree and a real SGLang server is started on one or two GPUs as a rank subset of TP8/EP8; also load generator, output comparison, profilers, and CPU tests. |
| `tools/score_model/` | The throughput model calibrated on the scored runs. |
| `tools/step_values.py` | Reads a diagnostic's per-step timings from a run's startup log. |
| `proofs/` | Lean 4 files (see METHOD.md for what they do and do not show). |
| `METHOD.md` | How the work was run. |
| `NOTICE`, `LICENSE` | Credits and Apache-2.0 text. |

## Method in short

- **One scored run and three checks a day**, so every submission was a decision made on evidence: layer and kernel
  benches, static audits of the compiled code, and an explicit yes from the author before any scored run or paid GPU use.
- **Benches on a single rented H100/H200 on Modal**, with a cost cap stated before each step. The author states that the
  whole project used about $30 of Modal credits.
- **A throughput model and a speed-of-light floor per operation** to decide where time could still be gained. The model
  showed that at 16 and 32 users the score is decided by prefill (first turn and later turns), not by decode kernels.
- **SASS and Nsight Compute audits**, and **Lean 4 proofs** of the arithmetic of the score model and of some constants.
- **The code was written mostly by coding agents** (Claude Code, with second-opinion reviews by Codex and Gemini) under the
  author's direction. The author set the goals and rules, chose what to build, measure and submit, and accepted or rejected
  results by measurement. Details and limits are in [METHOD.md](METHOD.md).

## Limits

- **Single scored runs.** There is one scored run per day, and the notes put the run-to-run and container-to-container
  noise at about 2 to 3 percent. Steps smaller than that (for example 1.431x to 1.447x) are not separable from noise.
- **Some gains are not established.** Several were measured only on a layer bench or by the model. The model predicted
  1.48x to 1.50x for the 17 Nov patch; the run scored 1.447x. For the last day, the notes estimated the KV-ratio flag at
  between 0 and +2.2 percent of score, while the day's score rose 9.8 percent over the previous run (1.505x to 1.652x);
  that rise also included kernel changes and noise, and the split between them was not measured.
- **Checks came back late.** From 15 November the check queue took about two days, so several check results, including
  the three launched with the final run, arrived after the track closed and could not inform submissions.
- **A single repetition at some loads.** In an early run the 32-user rung had one repetition and no variability estimate.
- **Lossless means the judge's checks passed, not bit-identical output.** The patches keep the same products, dtypes and
  FP32 accumulation as stock but change the order of FP32 sums in places, which the organizers' ruling allowed. The
  correctness checks passed in every scored run reported above.
- **The test rig is a rank subset, and its server smokes did not predict the judge.** With one or two GPUs it checks
  per-GPU shapes, the loader path and the scheduler, not the 8-GPU communication cost or the model's actual outputs. Its
  server smokes on dummy weights gave 0.31x (patch 05) and 0.79x (patch 06) against stock with first-token latency over 2x,
  for patches that scored 1.431x and 1.447x at the judge, and they could not confirm token equality with stock. Decisions
  therefore rested on layer and kernel benches and on the judge's checks.
- **Not reproducible here.** The judge's node and the stock baseline are not available outside the challenge. The kernel-track
  submission `bf16_proj` is described as the author's own work only because it carries no attribution header.

## License

Apache-2.0 (see `LICENSE`). The patches modify SGLang, which is Apache-2.0; other participants' public kernels are credited
in `NOTICE`.
