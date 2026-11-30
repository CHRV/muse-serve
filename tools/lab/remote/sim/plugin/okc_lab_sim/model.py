"""Hooks for layer truncation, dummy weights and the launch checks. sglang is imported inside the functions."""

import importlib
import inspect
import logging

from okc_lab_sim import dummy, preflight
from okc_lab_sim.registry import Hook
from okc_lab_sim.settings import drops_tensor

logger = logging.getLogger("okc_lab_sim")
WU = "srt/model_loader/weight_utils.py"


class FilteredSafeOpen:
    """A safetensors handle that does not list (so nobody reads) the tensors of dropped layers."""

    def __init__(self, handle, layers):
        self._handle, self._layers = handle, layers

    def __enter__(self):
        self._handle = self._handle.__enter__()
        return self

    def __exit__(self, *exc):
        return self._handle.__exit__(*exc)

    def keys(self):
        names = self._handle.keys()  # a safetensors handle, not a dict
        return [name for name in names if not drops_tensor(name, self._layers)]

    def __getattr__(self, name):
        return getattr(self._handle, name)


def target_only_override(original, args, kwargs):
    """`--json-model-override-args` reaches the draft config too; keep the text-config part off anything but the target."""
    bound = inspect.signature(original).bind(*args, **kwargs)
    override = bound.arguments.get("model_override_args")
    if not override or "text_config" not in override:
        return original(*args, **kwargs)
    bound.arguments["model_override_args"] = None
    base = original(*bound.args, **bound.kwargs)  # cached by get_config, so the second call below costs nothing extra
    if getattr(base, "model_type", None) == "muse_spark":
        bound.arguments["model_override_args"] = override
    else:
        rest = {key: value for key, value in override.items() if key != "text_config"}
        bound.arguments["model_override_args"] = rest or None
        logger.info("okc_lab_sim: layer override kept off the config of %s", bound.arguments.get("model"))
    return original(*bound.args, **bound.kwargs)


def hooks(cfg):
    def get_config(original, *args, **kwargs):
        return target_only_override(original, args, kwargs)

    def dummy_weights(original, model, *args, **kwargs):
        original(model, *args, **kwargs)
        logger.info("okc_lab_sim: dummy weights repaired: %s", dummy.fix_dummy_params(model))

    def target_layer_ids(original, self, *, target_num_layers, draft_num_layers=None):
        try:
            return original(self, target_num_layers=target_num_layers, draft_num_layers=draft_num_layers)
        except ValueError:
            if self.target_layer_ids is None:
                raise
            from sglang.srt.speculative.dflash_utils import build_target_layer_ids

            ids = build_target_layer_ids(int(target_num_layers), len(self.target_layer_ids))
            logger.info("okc_lab_sim: draft target_layer_ids %s do not fit %s layers, using %s", self.target_layer_ids, target_num_layers, ids)
            return ids

    def init_parallel_runtime(*args, **kwargs):
        preflight.check(cfg)

    table = [Hook("sglang.srt.distributed.bootstrap.init_parallel_runtime", "before", init_parallel_runtime, ("srt/distributed/bootstrap.py:90",))]
    if cfg.layers is not None:
        table += [
            Hook("sglang.srt.utils.hf_transformers.config.get_config", "around", get_config,
                 ("srt/utils/hf_transformers/config.py:336", "srt/utils/hf_transformers/config.py:405", "srt/configs/model_config.py:620")),
            Hook("sglang.srt.speculative.dflash_utils.DFlashDraftConfig.resolve_target_layer_ids", "around", target_layer_ids,
                 ("srt/speculative/dflash_utils.py:556", "srt/speculative/dflash_utils.py:578")),
        ]
    if cfg.layers is not None and cfg.weights == "real":
        try:
            real_safe_open = importlib.import_module("safetensors").safe_open
        except ImportError:  # the target does not resolve either, which install() reports by name
            real_safe_open = None

        def safe_open(*args, **kwargs):
            return FilteredSafeOpen(real_safe_open(*args, **kwargs), cfg.layers)

        table.append(Hook("safetensors.safe_open", "replace", safe_open, (f"{WU}:1177", f"{WU}:1354")))
    if cfg.weights == "dummy":
        table.append(Hook("sglang.srt.model_loader.weight_utils.initialize_dummy_weights", "around", dummy_weights, (f"{WU}:1740",)))
    return table
