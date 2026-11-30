"""Launch side of the rank-subset simulation: what the server process needs besides the caller's own flags.

Standard library only. `launch_overrides` is called with `dataclasses.asdict(spec.ServerSpec)` and the directory that
holds the target's config.json. The caller adds the rest (`--tp-size 8 --ep-size 8`, model paths, `--load-format dummy`
when weights == "dummy", HiCache size, port); the plugin refuses a launch where one of those is wrong.
"""

import json
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent / "plugin"
PLUGIN_NAME = "okc_lab_sim"
ENV = "OKC_LAB_SIM"


def truncated_text_config(config, layers):
    """The `text_config` override that keeps the first `layers` layers: the count and every per-layer list."""
    text = config.get("text_config")
    if not isinstance(text, dict) or "num_hidden_layers" not in text:
        raise ValueError("config.json has no text_config.num_hidden_layers; cannot truncate")
    total = text["num_hidden_layers"]
    if layers > total:
        raise ValueError(f"cannot keep {layers} layers of a {total}-layer model")
    override = {"num_hidden_layers": layers}
    for key, value in text.items():
        if isinstance(value, list) and len(value) == total:
            override[key] = value[:layers]
    kinds = set(override.get("layer_types", []))
    if "layer_types" in override and kinds != set(text["layer_types"]):
        raise ValueError(f"the first {layers} layers hold only {sorted(kinds)}; keep more layers so both attention kinds exist")
    return override


def override_args(model_dir, layers):
    """The `--json-model-override-args` value, or None when all layers are kept."""
    path = Path(model_dir) / "config.json"
    if not path.is_file():
        raise ValueError(f"truncating to {layers} layers needs the target's config.json, not found at {path}")
    config = json.loads(path.read_text())
    override = truncated_text_config(config, layers)
    if layers == config["text_config"]["num_hidden_layers"]:
        return None
    return json.dumps({"text_config": override}, separators=(",", ":"), sort_keys=True)


def launch_overrides(server, model_dir):
    live, tp, layers, weights = server["live"], server["tp"], server["layers"], server["weights"]
    if live not in (1, 2) or tp != 8 or weights not in ("dummy", "real"):
        raise ValueError(f"unsupported simulation: live={live} tp={tp} weights={weights}")
    sim = {"live": live, "tp": tp, "layers": layers, "weights": weights}
    flags = ["--disable-custom-all-reduce"]  # custom all-reduce needs all 8 peers
    if layers is not None:
        value = override_args(model_dir, layers)
        if value is not None:
            flags += ["--json-model-override-args", value]
    return {
        "pythonpath": [str(PLUGIN_DIR)],
        "env": {ENV: json.dumps(sim, sort_keys=True), "SGLANG_PLUGINS": PLUGIN_NAME},
        "flags": flags,
    }
