"""Refuse a launch whose flags would reach a collective the simulation does not model (no GPU time wasted on a hang)."""

from okc_lab_sim.settings import Settings


def problems(cfg: Settings, parallel, exec_, schedule, model):
    """Pure check on the published runtime context; returns a list of messages (empty = fine)."""
    lf = model.load_format
    checks = [
        (parallel.tp_size == cfg.tp and parallel.moe_ep_size == cfg.tp, "--tp-size and --ep-size must both be 8"),
        (parallel.pp_size == 1 and parallel.attn_dp_size == 1, "pipeline and attention data parallelism must be off"),
        (not parallel.enable_tp_lm_head_all_to_all, "--enable-tp-lm-head-all-to-all needs an all-to-all"),
        (exec_.moe.moe_a2a_backend in (None, "none"), "--moe-a2a-backend must be none (MoE uses an all-reduce)"),
        (exec_.comm.disable_custom_all_reduce, "--disable-custom-all-reduce is required (it needs all 8 peers)"),
        (not exec_.comm.enable_mscclpp and not exec_.comm.enable_torch_symm_mem, "mscclpp / torch symm mem need 8 peers"),
        (not exec_.comm.enable_symm_mem, "--enable-symm-mem needs 8 peers"),
        (exec_.comm.flashinfer_allreduce_fusion_backend is None, "the FlashInfer all-reduce fusion needs 8 peers"),
        (not schedule.enable_prefill_delayer, "--enable-prefill-delayer sizes its gather buffer for 8 ranks"),
        ((getattr(lf, "value", lf) == "dummy") == (cfg.weights == "dummy"), f"--load-format {lf} does not match weights={cfg.weights}"),
    ]
    return [message for ok, message in checks if not ok]


def check(cfg: Settings):
    from sglang.srt.runtime_context import (
        get_exec,
        get_model,
        get_parallel,
        get_schedule,
    )

    found = problems(cfg, get_parallel(), get_exec(), get_schedule(), get_model())
    if found:
        raise RuntimeError("okc_lab_sim preflight failed: " + "; ".join(found))
