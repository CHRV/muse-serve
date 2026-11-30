# Rank subset and truncation: notes

Status: written and tested on CPU only. Nothing here has run on a GPU or inside the judge image. Every stock `path:line`
is relative to `work/out_ab/stock_pin/python/sglang/` (pin 297e54fd) and was checked against that tree (`tests/test_sim.py`
re-checks every line cited in the hook table).

## How it works

- `plugin/okc_lab_sim-0.0.dist-info/entry_points.txt` registers `okc_lab_sim = okc_lab_sim:load` in group `sglang.srt.plugins`.
  With `tools/lab/remote/sim/plugin` on `PYTHONPATH`, `importlib.metadata.entry_points(group=...)` finds it
  (`srt/plugins/__init__.py:57`), `ep.load()` imports `okc_lab_sim` (`:80`) and `load_plugins()` calls `load()` with no
  argument (`:133`). This runs in the main process (`launch_server.py:79`), in every scheduler (`managers/scheduler.py:6323`) and
  in the detokenizer (`managers/detokenizer_manager.py:552`), since all of them inherit `PYTHONPATH` and `OKC_LAB_SIM`.
- `SGLANG_PLUGINS` is not required (empty = everything found is loaded). `config.py` sets it to `okc_lab_sim` so that nothing
  else installed in the image can load.
- `load()` returns at once when `OKC_LAB_SIM` is absent (nothing imported besides `os`; tested).
- `OKC_LAB_SIM` = `{"live": 1|2, "tp": 8, "layers": N|null, "weights": "dummy"|"real"}` (`settings.py`, validated).
- One code path for live 1 and 2: real `torch.distributed` world of `live` processes (NCCL for device groups, gloo for cpu groups, as
  stock), every model-parallel `GroupCoordinator` keeps `world_size == 8` and the real `rank_in_group`, and its torch groups hold
  the live ranks only. I did not use torch's fake process group: it would be a second path, with unknown behaviour for CUDA tensors,
  pynccl and `monitored_barrier` in torch 2.14.1, and it gains nothing (a 1-member NCCL group is legal).
- Hook failures are fatal. Stock swallows both an exception in a plugin function (`srt/plugins/__init__.py:135`) and a failure to
  apply a hook (`srt/plugins/hook_registry.py:165`), so a missing target would give a silent unmodified 8-rank launch. `registry.install`
  resolves every target first, applies the hooks itself, checks `HookRegistry._patched`, and raises `SystemExit` (not caught by
  `except Exception`) naming the target. Any other exception in the plugin is turned into `SystemExit(2)` as well.
- One INFO line per hook (`okc_lab_sim hook <kind> <target> (relies on ...)`) and one `okc_lab_sim: pid ... settings ...` line per
  process. The caller should check that these lines are in the server log (a plugin that is not found is a silent no-op; it would then
  try to start 8 ranks and fail on the missing devices).

## (a) Collective call sites on the TP / EP / world groups

"natural" = the call goes to the live torch group (`cpu_group` or `device_group` contain the live ranks only) and is correct as is.
Groups are the TP group, which is also the attention-TP and EP group at TP8/EP8 (`parallel_state.py:2797,2895`), and the world group.

- `bootstrap.py:322` -> `parallel_state.py:2517` `init_process_group(world_size=8)`: world init. Treatment: hook: `world_size = live`
- `parallel_state.py:2643` `get_world_size()` in `initialize_model_parallel`: must equal tp*pp. Treatment: hook: reports 8 during that call only
- `parallel_state.py:372,394` `new_group` x2 per rank list (all groups: TP, singletons of PP, SELF_PP, ATTN_CP, MOE_DP, MOE_TP): creates device and
  gloo groups. Treatment: hook: live members only; lists with no live member skipped on every process
- `parallel_state.py:463` pynccl, `:471` mscclpp, `:502` custom all-reduce, `:495` PCIe IPC (`pcie_ipc_ar.py:98`, off by default
  `environ.py:1539`), `:535` symm-mem, `:556-568` message queue:
  communicators that need 8 peers. Treatment: hook forces them off; pynccl kept only for live == 2 (real 2-rank communicator,
  needed inside CUDA graphs)
- `GroupCoordinator.all_reduce` -> `_all_reduce_in_place` / `_all_reduce_out_place` (`:1065`, `:1018`): embedding (`vocab_parallel_embedding.py:533`),
  o_proj (`linear.py:1809`), dense MLP (`linear.py:1822,1824`), MoE (`muse_spark.py:725,761`): the 2 per layer all-reduces. Treatment: live 1: no-op /
  clone (also inside CUDA graphs). live 2: stock code over the 2-rank group (pynccl in graphs, NCCL eager)
- `_all_gather_into_tensor` (`:1289`) <- `all_gather`: column-parallel gather (`linear.py:636`), logits gather (`logits_processor.py:1036,1117,1134`),
  DFLASH argmax gathers (`dflash_worker_v2.py:203-204,1800-1801`), draft embedding (`dflash_dp.py:31`), image embeds (`muse_spark_omni.py:91`):
  width-8 shapes. Treatment: hook: 8 chunks; live ranks' data in their slots, local data in the others
- `logits_processor.py:517` `MultimemAllGatherer` (NVLS multicast all-gather of the logits shards): symmetric-memory rendezvous on the TP device
  group, kernel world size = group size. Treatment: hook: `enabled=False`, falls back to `tensor_model_parallel_all_gather` (the hook above)
- `_reduce_scatter_tensor` (`:1116`): not reached on this path (SP / DP attention only). Treatment: hook: chunk of the sum over live ranks (live 1:
  the chunk)
- `_all_to_all_single` (`:1203`), `logits_processor.py:1315` `_tp_lm_head_all_to_all`, `bootstrap.py:170` prewarm: only with
  `--enable-tp-lm-head-all-to-all`, which needs attention DP (`overrides.py:1400-1430`). Treatment: preflight refuses the flag; hook raises
  `NotImplementedError`
- `all_gather_object` (`:1607`) <- `step_timing.diff`, LoRA, encoder disagg: list of 8. Treatment: hook: live results, padded to 8 with the local
  object
- `broadcast` (`:1547`): `spec_tp_sync.py:137`, `muse_spark_omni.py:78`: tensor from rank 0. Treatment: live 1: identity (a size-1 NCCL broadcast
  would be captured in graphs); live 2: stock over the live group
- `request_receiver.py:206-210` `broadcast_pyobj(tp_group.cpu_group, src=ranks[0])`: request fan-out. Treatment: natural (gloo broadcast, tested 1 and
  2 processes)
- `tp_worker.py:381-386` seed `broadcast_pyobj` on `world_group.cpu_group`: seed sync. Treatment: natural
- `load_model_utils.py:374-390` `dist.monitored_barrier(tp cpu_group)`, called from `model_runner.py:1406,1429`: post-load barrier. Treatment: natural
  (gloo `monitored_barrier` tested on 1- and 2-member groups)
- `bootstrap.py:207-212`, `utils/common.py:571`, `kv_cache_configurator.py:3004,3113`, `kv_pool_runtime.py:72`, `cuda_graph_setup.py:349` MIN
  all-reduce of free memory on `world_group.cpu_group`: memory baselines and KV sizing. Treatment: natural
- `bootstrap.py:214,441` `_check_tp_memory_balance`: local comparison. Treatment: natural
- `bootstrap.py:161-164` `_prewarm_nccl`: off on NVIDIA (`exec_.py:744`). Treatment: natural if enabled (all-reduce on the live group)
- `unified_radix_cache.py:355-386` HiCache consensus all-reduces (`_all_reduce_attn_groups`, `_all_reduce`), `kv_cache_builder.py:402-405`: MIN/MAX
  over cache groups. Treatment: natural: they size from `get_world_size(group)` of the live cpu groups
- `cache_controller.py:405-430` `create_custom_parallel_group`: HiCache sync groups. Treatment: natural (built from the live groups' ranks)
- `hicache_auto_size.py:105`: MIN of ratio on world cpu group. Treatment: natural
- `pool_host/base.py:68-105` `ranks_per_host` (host RAM budget / `launch_world_size` = 8): HiCache host pool limit. Treatment: hook: returns `live`
- `scheduler.py:2310-2321,2750-2830` (multimodal broadcast, errors), `request_receiver.py:255-300` (mm feature barriers): CPU group ops. Treatment:
  natural
- `scheduler.py:5627`, `base_runner.py:764`, `prefill_cuda_graph_runner.py:699`, `full_cuda_graph_backend.py:164`, `GroupCoordinator.barrier`
  (`:2053`): `barrier(cpu_group)`. Treatment: natural
- `sampler.py:348,718` (env `SYNC_TOKEN_IDS_ACROSS_TP`, off): token broadcast on device group. Treatment: natural if enabled
- `prefill_delayer.py:119-135`, `dp_attention.py`, `layernorm_sp.py`, `layer_boundary/*`, `token_dispatcher/*`, `forward_batch_info.py:1959-1968`:
  buffers sized for 8 ranks. Treatment: not reached; preflight refuses prefill delayer, attention DP, `--moe-a2a-backend`, FlashInfer AR fusion,
  symm-mem
- `muse_spark.py:731,746,812` `gemm_ag`, `all_gather_norm_residual` (CustomAllReduceV2 multicast): judge-only fast paths. Treatment: `ca_comm` is
  None, so `gemm_ag_supported` is False: plain bf16 GEMM (see fidelity)
- `GroupCoordinator.gather`, `all_gatherv`, `reduce_scatterv`, `broadcast_object_list`, `send/recv`, `all_gather(output_tensor_list=)`: no caller on
  the Muse + DFLASH path. Treatment: not hooked

## (b) Hooks

`kind` is the `HookRegistry` type. `relies` are the stock lines the hook depends on (the first is the target's definition).

| Target | Kind | Relies on |
|---|---|---|
| `sglang.srt.entrypoints.engine._calculate_rank_ranges` (main process only) | after | srt/entrypoints/engine.py:2045, 928, 934 |
| `sglang.srt.distributed.parallel_state.init_distributed_environment` | before | srt/distributed/parallel_state.py:2468; srt/distributed/bootstrap.py:322 |
| `...parallel_state.initialize_model_parallel` | around | parallel_state.py:2566, 2643 |
| `...parallel_state.GroupCoordinator.__init__` | around | parallel_state.py:295, 372, 394 |
| `...GroupCoordinator._all_reduce_in_place` | around | parallel_state.py:1065 |
| `...GroupCoordinator._all_reduce_out_place` | around | parallel_state.py:1018 |
| `...GroupCoordinator._all_gather_into_tensor` | replace | parallel_state.py:1289 |
| `...GroupCoordinator._reduce_scatter_tensor` | replace | parallel_state.py:1116 |
| `...GroupCoordinator._all_to_all_single` | replace | parallel_state.py:1203 |
| `...GroupCoordinator.all_gather_object` | replace | parallel_state.py:1607 |
| `...GroupCoordinator.broadcast` | around | parallel_state.py:1547 |
| `sglang.srt.distributed.device_communicators.triton_symm_mem_ag.MultimemAllGatherer.__init__` | around | triton_symm_mem_ag.py:459; logits_processor.py:517 |
| `sglang.srt.mem_cache.pool_host.base.ranks_per_host` | replace | pool_host/base.py:68 |
| `sglang.srt.distributed.bootstrap.init_parallel_runtime` (preflight) | before | bootstrap.py:90 |
| `sglang.srt.model_loader.weight_utils.initialize_dummy_weights` (weights = dummy) | around | weight_utils.py:1740 |
| `sglang.srt.utils.hf_transformers.config.get_config` (layers set) | around | hf_transformers/config.py:336, 405; model_config.py:620 |
| `sglang.srt.speculative.dflash_utils.DFlashDraftConfig.resolve_target_layer_ids` (layers set) | around | dflash_utils.py:556, 578 |
| `safetensors.safe_open` (layers set, weights = real) | replace | weight_utils.py:1177, 1354 |

What each does that is not obvious:
- `GroupCoordinator.__init__`: wraps `torch.distributed.new_group` for the duration of the call, and forces `use_pynccl = use_pynccl and live > 1`,
  `use_mscclpp`, `use_custom_allreduce`, `use_torch_symm_mem_all_reduce`, `use_message_queue_broadcaster` to False. pynccl on a 1-member
  group sets `available = False` but `graph_capture` still calls `change_state(enable=True)` (`pynccl.py:417`), after which any pynccl call
  would hit a missing `self.nccl`. With live 1 there is no pynccl at all.
- `get_config`: the override string given with `--json-model-override-args` is passed to the draft config too (`model_config.py:962`). The
  draft is a flat `DFlash2DraftModel` config (`models/dflash.py:1264`); its `text_config` would become a dict that `_get_text_config`
  (`dflash_utils.py:426`) returns, so the draft would get N layers. The hook keeps the `text_config` key off any config whose
  `model_type` is not `muse_spark`.
- `safe_open`: the stock iterators open every shard with `safetensors.safe_open` and read `f.keys()`
  (`weight_utils.py:1177,1354`); the proxy lists only tensors that pass `settings.drops_tensor` (names `model.language_model.layers.<k>.`
  with k >= N), so they are not read. Draft names (`layers.<k>.` / `model.layers.<k>.`) and the vision/audio towers are never touched.
  Not covered: `--weight-loader-disable-mmap` (reads whole files, then `load_weights` raises on the extra tensors) and the fastsafetensors loader.

## Layer truncation

- `config.py` reads the target's `config.json`, keeps `text_config.num_hidden_layers = N` and slices every list of that length
  (`layer_types`, `layer_rope_theta`, `mlp_layer_types`, whatever else is per-layer) and emits it as `--json-model-override-args`.
  It refuses a config.json that is missing, `N` larger than the model, or a prefix that lacks one of the attention kinds
  (the KV pools are split by `layer_types`, `model_config.py:2801-2810`).
- Vision (50 layers, TP-sharded: about 0.5 GB per rank) and audio towers are not truncated: small per rank, and the startup warmup sends
  an image request through them.
- Minimum N: 4. `build_target_layer_ids(N, draft_layers)` raises below 4 (`dflash_utils.py:374-379`) when the draft config has no
  `target_layer_ids`; the draft then taps layers `round(1 + i (N-4) / (draft-1))` of the truncated target (not the production ones).
  If the draft config does list explicit ids, stock raises for any id >= N (`dflash_utils.py:578-587`); the hook then falls back to
  `build_target_layer_ids(N, len(ids))`. The explicit ids of `RadixArk/Muse-Spark-Open-DFlash2` are not known to me.
  `set_dflash_layers_to_capture` re-checks the range (`muse_spark.py:1336-1350`).

## Dummy weights (`--load-format dummy`)

Verdict: needs a hook, and has one. Not run.
- Loader choice: `get_model_loader` returns `DummyModelLoader` first, before the ModelOpt loaders (`loader.py:4167-4168`), so the
  NVFP4 checkpoint is never read; only `config.json`, `hf_quant_config.json` (for `exclude_modules`, `weight_utils.py:269-380`) and
  the tokenizer files are needed.
- `DummyModelLoader.load_model` (`loader.py:1479-1525`) builds the model, calls `initialize_dummy_weights`, then `post_load_weights` and
  each module's `process_weights_after_loading` (not skipped for these modules), i.e. the real NVFP4 / Marlin post-processing runs.
- Problem with the stock initializer (`weight_utils.py:1740-1776`): it only fills floating tensors, from U(-1e-3, 1e-3) through fp16.
  The packed FP4 weights are `uint8` (`muse_spark_nvfp4_moe.py:100-101`: `gate_up_proj`, `down_proj`; ModelOpt linears: `weight`) and stay
  as `torch.empty` left them (not deterministic); the FP8 block scales (`float8_e4m3fn`) become 0 almost everywhere (values under
  2^-10 round to 0), which makes every expert weight 0; `input_scale` and k/v scales are random around 0 and are inverted later
  (`muse_spark_nvfp4_moe.py:146-160`). Only `weight_scale_2` / `weight_scale_inv` are set to 1.
- Hook (`dummy.py`, after the stock function): FP8 scales = 2^-7 (weights of about 0.004..0.05), `*input_scale`, `k/v/q_scale`,
  `weight_scale_2`, `weight_scale_inv` = 1, packed FP4 bytes = `randint(0, 256)` seeded by `crc32(name)`. Every FP4 bit pattern is a
  finite number (e2m1 has no NaN), so no pattern can give NaN by itself.
- Deterministic across launches: yes with the hook (constants, and seeded per-parameter generators; stock uses a fixed seed 1234 per
  parameter, independent of `--random-seed`). Every layer gets the same values (the seed depends on the name only for the bytes, on
  nothing for the floating tensors).
- Draft: `--speculative-draft-load-format dummy` exists (`arg_groups/fields/spec.py:51`) but is not needed: with no draft-specific value the
  draft runner uses `--load-format` (`load_model_utils.py:223`, `model_runner.py:1538-1550`).

## (c) Corrections to an earlier research note (not included)

1. "Fail loudly: raise at plugin load" does not work: a plugin exception and a failed hook are logged and swallowed
   (`plugins/__init__.py:135`, `hook_registry.py:165`). `SystemExit` after checking `HookRegistry._patched` is used instead.
2. Section 3 misses `MultimemAllGatherer` (`logits_processor.py:517`, `triton_symm_mem_ag.py:459-554`): it builds a symmetric-memory
   rendezvous on the TP device group and, with 2 live ranks and NVLS, would run its kernel with world size 2 and write a 2-shard-wide
   result where 8 shards are expected. Hooked off.
3. Section 3 misses the message-queue broadcaster (`SGLANG_USE_MESSAGE_QUEUE_BROADCASTER` defaults to True, `environ.py:373`, used at
   `parallel_state.py:2686` / ctor `:556-568`) and `ranks_per_host` (`pool_host/base.py:68`: the HiCache host budget is divided by
   `launch_world_size` = 8, so a 64 GB container would refuse a 9 GB pool).
4. Row E: the pynccl problem is not creation (a 1-member group gives `available = False`, `pynccl.py:66-69`) but `change_state(enable=True)`
   during graph capture (`pynccl.py:417-430`). Fixed by not creating it for live == 1.
5. Row C: the design returned the world group for lists with no live member; the hook returns `None` (the constructor only keeps groups
   of lists that hold the rank, `parallel_state.py:410-416`), and the sequence of `new_group` calls is identical on all processes.
6. Section 2, "gemm_ag / all_gather_norm_residual ... do not run on H200": only the `pre_expert_proj` use at `muse_spark.py:812` is gated on
   capability (10, 3). `_reduce_and_unpool` (`:731`) and `_defers_unpool_gather` (`:746`) only test `gemm_ag_supported` /
   `all_gather_norm_residual_supported`, which are true for a multicast `CustomAllReduceV2` (the judge log shows `multicast = True`).
   `post_expert_proj` exists because `moe_hidden_size` (4096) differs from `hidden_size` (8192) (`muse_spark.py:517`). So the judge probably
   runs it as a 1/8 GEMM + multicast gather; the rig runs the full GEMM.
7. Section 5: the shared override string breaks the draft in both layouts, not only the flat one: nested, `current.update(value)` rewrites the
   draft's layer count; flat, `setattr` puts a dict that `_get_text_config` returns (`dflash_utils.py:426-441`). Worked around by hook.
8. Line numbers: `init_process_group` is at `parallel_state.py:2517` (not 2501); `GroupCoordinator.__init__` is at `:295`; `_calculate_rank_ranges` is
   also used by the weight-cache daemon (`engine.py:757`, off) and `node_hosts_rust_server` (`engine.py:2083`, off).
9. The fake process group variant is not used (see "How it works").

## (d) Not verified without a GPU, by risk of a hang or a crash

1. NCCL with the filtered groups: `init_process_group(world_size=live)`, then width-8 coordinators over 1- or 2-member NCCL groups, size-1
   NCCL singleton groups, pynccl over 2 ranks, `monitored_barrier` on gloo. A mistake here is a hang at "Init parallel begin".
   Cheapest check: 2 GPUs, a 20-line script that runs `groups.live_new_group` + `new_group(..., backend="nccl")` + `gather_virtual` with
   `dist.all_gather_into_tensor` and an NCCL all-reduce, for live 1 and 2 (about a minute of GPU). The gloo part is already tested
   with 2 processes on CPU (torch 2.15; the image has 2.14.1).
2. Plugin discovery and hook application in the image, with its torch 2.14.1 and sglang: `functools.wraps` on a class for
   `safetensors.safe_open`, `get_config` being an lru wrapper, REPLACE on module functions imported by name. No GPU needed: in the `cpu`
   function run `OKC_LAB_SIM=... python -c "from sglang.srt.plugins import load_plugins; load_plugins()"` for each of
   live in (1, 2) x weights in (dummy, real) x layers in (None, 8) and look for `okc_lab_sim hook` lines. The preflight hook only runs in a scheduler.
3. CUDA-graph capture of the replaced collectives: live 2 allocates `tmp` inside a captured `_all_gather_into_tensor` and calls pynccl
   `all_gather`; live 1 captures plain copies. First run with `--gpus 2 --layers 4 --weights dummy`, watch the capture of the target prefill and verify graphs.
4. Dummy weights: finiteness of the forward (no NaN logits) and that the Marlin repack accepts random FP4 bytes. Check: a single 16-token
   request, and the log line `dummy weights repaired: {...}` (counts must be > 0 for all three kinds).
5. The draft is not given the layer override (log line `layer override kept off the config of ...`), and the draft keeps its own layer count.
6. DFLASH with N = 4..8: capture ids, `set_dflash_layers_to_capture`, and that the first N layers contain both attention kinds with
   the real `layer_types` (config.py checks this against the real config.json before launch).
7. The startup warmup is a chat request with an image (`http_server.py:2360-2452` per the design doc): vision tower, `muse_spark_omni.py:78,91`
   (`broadcast` and `all_gather` on the TP group), `--mm-feature-transport cpu` barriers (`request_receiver.py:255-300`).
8. Host RAM: with real weights, each live rank reads all shards (`buffered_multi_thread_safetensors_weights_iterator`, up to 10 shards in
   memory); with the filter, only the kept tensors are materialised, but `safe_open` still maps the files.
9. Sampling with temperature > 0 and 2 live ranks: each rank sees a different 8-slot logits array, so random draws may differ and
   the ranks may diverge (then a collective could hang). Temperature 0 is safe (same argmax on both ranks: they see the same set of
   shard values and ties go to the first slot). Do not use non-greedy requests with live 2, or set `SYNC_TOKEN_IDS_ACROSS_TP=1` and test it.
10. HiCache with the real consensus all-reduces on a 1-member gloo group; `ranks_per_host` hook; pinned host allocation time.

## (e) Known fidelity limits

- Outputs are not the model's: the other ranks' partial sums are missing (live 1) or only 2 of 8 are summed (live 2). Routing, DFLASH
  acceptance length and EOS statistics are not the judge's; dummy weights are random in any case.
- No custom all-reduce, no NVLS: communication time is absent (live 1) or a 2-rank NCCL / pynccl time (live 2). The logits gather is a copy
  (live 1) or a 2-rank NCCL gather instead of the multimem kernel.
- The judge probably runs `post_expert_proj` as `gemm_ag` (item 6 above) and may use `all_gather_norm_residual`; the rig runs the full
  `post_expert_proj` GEMM (8x the weight bytes per layer for that projection) and the separate gather/norm.
- Dummy weights: identical values in all layers, constant FP8 scales, no outliers; speed is data-independent except for power and clocks.
- Truncation keeps per-step fixed costs (embedding, LM head, draft with its 5 layers, vision) and scales the per-layer part by N/62; KV
  capacity, prefill graph size and HiCache pool differ from the full model. The kept layers are the first N, with their mix of sliding and full attention.
- 1 or 2 scheduler processes instead of 8: the CPU side (request broadcast, GIL contention across co-located schedulers, NUMA binding) is lighter.
- Host side of a decode step: the Python launch of the collectives is absent for live 1 (no-ops), so the CPU-bound part of a step is slightly shorter.
- The rig supports only the flags checked by `preflight.py`: TP8/EP8, no attention DP, no pipeline parallelism, no prefill delayer, no A2A
  backend, no FlashInfer all-reduce fusion, no symmetric memory.

## Tests

`CUDA_VISIBLE_DEVICES= PYTHONPATH=work/out_ab/stock_pin/python:tools/lab/remote/sim/plugin:tools/lab/remote:tools/lab work/.venv_cu13/bin/python -m
unittest discover -s tools/lab/tests -p 'test_sim*.py'`

The stock tree does not import on this CPU environment (`orjson` and others are missing), so hook targets are checked with `ast`, and the real
`hook_registry.py` is loaded from its file for the install tests. `test_sim_groups.py` starts real gloo processes (1 and 2) for the group
construction, the virtual-width collectives, object gathers, `monitored_barrier` and the request-style broadcast. What no CPU test covers:
NCCL, pynccl, CUDA graphs, the real `GroupCoordinator` constructor, the real model.
