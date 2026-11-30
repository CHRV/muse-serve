# Method

How the serving work was run, what evidence each decision rested on, and where that evidence is thin. Numbers come from the
author's working notes and from the judge's output (`okc serve status`); where a number is an estimate it is called one.

## 1. Budget and decision rule

The track allows one scored run (up to 90 minutes on a whole 8xH200 node) and three unscored check runs per day, reset at
00:00 UTC. A check at one load takes about 25 minutes. This shaped everything:

- A scored run is irreversible and counts, so each one was chosen among candidates that had passed local and bench
  checks, and was submitted only after an explicit yes from the author. Agents were instructed never to submit, and never
  to start a paid GPU job, without being asked.
- Checks were used as pre-flight runs of the next day's candidate (correctness, memory, one load's speed). From
  15 November the check queue took about two days, so later checks often returned after the decision they were meant to
  inform, and a few after the track closed.
- Between submissions the evidence came from three places: CPU-only work (static analysis, compilation for `sm_90a`, tests
  on stand-ins), one-GPU benches on Modal, and the judge's own numbers from the previous scored run, analysed in detail.

On the last day the agents recommended spending the final scored run on the best candidate plus one more launch flag
(`--enable-nccl-nvls`, estimated at +0.3 percent, with a 5 to 15 percent risk of a crash or a failed correctness check).
The author declined and the 1.652x run stood. Checks of that flag, which arrived after the close, showed +0.7 to +1.4
percent at 16 and 32 users and about 0 at one user: within noise, as estimated.

## 2. Test rig on Modal (`tools/lab/`)

- **Layer benches.** One decoder layer, on one rented H100 or H200, at the serving shapes (verify blocks of 8 to 256
  tokens for 1 to 32 users; prefill of 753, 3012, 12048 and 16384 tokens), timed as CUDA-graph replays. Two builds are
  compared in the same session, and individual switches can be toggled inside one process, because noise between
  containers was about 2 to 3 percent: a layer-bench difference of that size between two processes was not counted as
  a gain. Every case also checks that outputs stay within bounds and that the top-8 expert ids are equal.
- **Kernel benches.** A kernel alone against the previous kernel on identical inputs, comparing bytes (`torch.equal`) at
  every call where the change was meant to keep outputs identical, with buffers poisoned between variants.
- **Rank-subset server.** A real SGLang server (HTTP, tokenizer, scheduler, chunked prefill, DFlash, CUDA graphs, the
  real weight loader) started on 1 or 2 GPUs as rank r of TP8/EP8, so per-GPU tensor shapes and memory are the judge's.
  The other ranks' partial sums are missing, so outputs are not the model's, and 8-rank communication cost is not
  visible. It was meant to compare a patch with stock for token equality and speed ratios, after calibration against scored
  runs. In practice its server smokes did not predict the judge: patches that scored 1.431x and 1.447x showed 0.31x and
  0.79x against stock there with first-token latency over 2x, and with dummy weights the first token already differed from
  stock. Decisions rested on the layer and kernel benches below and on the judge's checks, not on that smoke.
- **Cost control.** The client prints a cost bound before a launch (GPUs x time limit x the published per-second rate) and
  refuses to start a GPU job without `--yes`. Each step was proposed with a cap, typically between $0.15 and $1.2: for
  example a single-GPU shape check capped at $0.15, a five-case layer A/B at $0.38, a 12-case A/B at $0.75, and one
  afternoon of about 30 short H100 launches (35 to 120 s each) at about $1.2 to $1.5. The author states that the whole
  project used about $30 of Modal credits.
- **Local gate.** Before a patch could be submitted, a local check verified the size limit, line length, allowed paths,
  that it applies to the pinned tree, and that it compiles. `okc` itself was not run for this.

## 3. Model, floor and where to spend effort

- **Throughput model** (`tools/score_model/`). Per-GPU throughput is `c * N / (8 T)` (c users, N tokens presented per
  conversation, T node time per conversation), with `T(c) = c * S + C * t(c)`: S is serial prefill work per conversation,
  C the number of DFlash verify cycles, t(c) the cycle time. It is calibrated on the scored runs and reproduces their
  throughput within 2 to 3 percent and the judge's frontier points within 0.5 percent (run 57).
- **What it showed.** For this build prefill accounts for about 40, 70, 86 and 91 percent of time per conversation at 1,
  4, 16 and 32 users. Decode-kernel gains therefore matter little at 16 and 32 users; first-turn prefill, later-turn
  overhead and KV capacity matter most. This redirected effort from verify kernels to C2 (prefill experts), the later-turn
  path (HTTP validation), pooler sharding and KV memory.
- **Where it was wrong.** It predicted 1.48x to 1.50x for the 17 Nov patch, which scored 1.447x.
- **Floor per operation.** For each op, floor = max(bytes / 4.8 TB/s, FLOPs / 989 TFLOP/s) at the per-GPU shard shapes,
  compared with the stock time and ours. Examples from the notes (one GPU, one layer): router at 8 tokens, floor 1.8 us,
  stock 26 us, ours about 3.4 us; routed experts at 8 tokens, floor about 37 us, kernel A 89 us (2.4x); experts at 16k
  prefill tokens, floor about 3.1 ms, C2 4.77 ms (1.54x). The floors were recomputed from real bytes at one point
  (the judge's published figure for the experts was lower than this recomputed floor and was treated as unreachable).

## 4. Static audits and profiling

- **SASS audits.** Compiled for `sm_90a` offline and read at the instruction level. Findings that changed code: ptxas
  was moving `griddepcontrol.wait` above every weight load in seven kernels, so the PDL prefetch the source asked for
  did not exist (0 loads before the wait); the fix made the loads real (patch 06). An attempt to keep two HGMMA groups
  in flight in kernel A made ptxas report that the WGMMA was serialised for lack of registers, and was reverted.
- **Nsight Compute / stall sampling** on H200 for kernel A (for example 203 us at 32 verify requests, 3.3 TB/s DRAM, about
  8 percent of stall samples on barrier waits against a computed floor of 138 us) and for the attention kernel, to decide
  which waits were worth attacking and which were diagnostics only.
- **Allocator model.** A model of PyTorch's caching allocator reproduced the roughly 13 GiB of unexplained memory seen at
  serving time and predicted that `empty_cache()` before each layer's conversion would return it (patch 04). The effect
  on KV capacity at the judge was read from the next run, not measured separately.
- **Negative results** (kept in the notes, not shipped): a paged FP8 prefill attention was 1.31x slower than FA3 on the
  bench (dropped); a persistent MoE overlapping expert compute with communication on two green contexts was neutral
  within 3 percent at realistic communication cost; a polynomial `exp2` in attention was slower (369 us against 288 us); per-row bulk copies
  were 10x slower; several kernel-A variants gave no gain. Gain claims were dropped when the bench did not support them.

## 5. Proofs (`proofs/`)

Lean 4 with Mathlib. The files prove arithmetic, not kernel correctness:

- `Bounds.lean`, `ScoreModel.lean`: bounds of the score model, for example that decode improvements alone cannot lift the
  score at 32 users by more than 1.11x whatever the decode time becomes, and what prefill speed-up a hypothetical target
  would need. Writing them corrected an earlier hand claim that was too optimistic.
- `FrontierX2.lean`, `FrontierX2_chain.lean`: log-log frontier interpolation never falls below its faster endpoint, and the
  chain from there to a score, with every model input as a hypothesis. A reviewer noted that describing this as having
  proved a score target would oversell it; the proofs hold only if the model's inputs do.
- `E4M3Exp2.lean`, `E4M3Constants.lean`: correct rounding of `exp2` to FP8 E4M3 by thresholds, and certified FP32
  constants. This was explored as a way to speed up the attention softmax; it was checked exhaustively on CPU over about
  1.1 billion FP32 inputs, and was not shipped (the diff would have exceeded the size limit and no reliable attention gain
  was found for the night).

## 6. Working with coding agents

The code and notes were produced mostly by coding agents: Claude Code (several sessions, including sub-agents given a
written brief and a tree of their own), with second-opinion reviews by Codex and Gemini and by separate Claude sessions.
The author directed the work:

- fixed the rules for the agents (a project instruction file: read `RULES.md` first; ask before any GPU use; never submit
  unless asked; lossless only; CuTe DSL only for new kernels; small readable files);
- chose which streams to run (projections, router, attention, prefill experts, pooler, KV memory, communication), which
  candidates to merge and which to drop;
- approved every GPU run and every scored submission, and decided between recommendations that disagreed;
- accepted a change only on measurement: bytes equal on the kernel bench, layer-bench deltas outside the noise, a passing
  judge check, or a scored run.

Agent briefs carried hard rules, for example: no GPU, network, Modal or `okc`; edit only your own tree; keep outputs
bit-identical to the scored kernel so that a GPU bench can prove the change by comparing bytes, and stop and report if a
faster design needs another summation order. Reviews were used to find defects and to price proposals: a review of
70-odd proposed ideas marked several as about zero gain and ruled others out because they contradicted decisions the
organizers had given; the agents' own earlier claims were corrected more than once by a reviewer or a proof.

None of this removes the usual caveat: much of the implementation was written by models, and its correctness rests on
the measurements and the judge's checks, not on the author having written each line.

## 7. Honest limits

See the README. In addition: the notes record several items as "never run on 8 GPUs in the real server" at the time of
submission (for example the CuTe verify attention in the captured verify graphs and the NCCL gather in the breakable prefill
graph on 8 ranks); they ran for the first time on the judge, in a check or a scored run, and the judge's correctness checks and
memory limit passed there.
