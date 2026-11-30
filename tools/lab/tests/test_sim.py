"""CPU tests of the rank-subset plugin and its launcher side. Run:

    CUDA_VISIBLE_DEVICES= PYTHONPATH=work/out_ab/stock_pin/python:tools/lab/remote/sim/plugin:tools/lab/remote:tools/lab \
        work/.venv_cu13/bin/python -m unittest discover -s tools/lab/tests -p 'test_sim*.py'

The hook table, installation and discovery are in test_sim_hooks.py; real multi-process groups in test_sim_groups.py.
"""

import dataclasses
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
PLUGIN = LAB / "remote" / "sim" / "plugin"
for path in (PLUGIN, LAB / "remote", LAB):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch
from okc_lab_sim import collectives, dummy, groups, model, preflight, settings
from sim import config
from spec import ServerSpec


def synthetic_config(layers=62):
    """Per-layer lists as in the target's config.json: 1 full-attention layer every 4 (the real pattern is not known)."""
    kinds = ["sliding_attention" if i % 4 != 3 else "full_attention" for i in range(layers)]
    return {
        "architectures": ["MuseSparkForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": layers,
            "layer_types": kinds,
            "layer_rope_theta": [500000.0] * layers,
            "mlp_layer_types": ["sparse"] * layers,
            "hidden_size": 8192,
            "short_list": [1, 2, 3],
        },
        "vision_config": {"num_hidden_layers": 50},
    }


def server_dict(**changes):
    return dataclasses.asdict(ServerSpec(**changes))


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        (self.dir / "config.json").write_text(json.dumps(synthetic_config()))

    def test_truncation_is_consistent_json(self):
        out = config.launch_overrides(server_dict(layers=8), self.dir)
        value = out["flags"][out["flags"].index("--json-model-override-args") + 1]
        text = json.loads(value)["text_config"]
        self.assertEqual(text["num_hidden_layers"], 8)
        for key in ("layer_types", "layer_rope_theta", "mlp_layer_types"):
            self.assertEqual(len(text[key]), 8, key)
        self.assertEqual(text["layer_types"], synthetic_config()["text_config"]["layer_types"][:8])
        self.assertNotIn("hidden_size", text)
        self.assertNotIn("short_list", text)
        self.assertNotIn("vision_config", json.loads(value))

    def test_environment_and_plugin_path(self):
        out = config.launch_overrides(server_dict(live=2, layers=8, weights="real"), self.dir)
        self.assertEqual(settings.parse(out["env"]["OKC_LAB_SIM"]), settings.Settings(live=2, tp=8, layers=8, weights="real"))
        self.assertEqual(out["env"]["SGLANG_PLUGINS"], "okc_lab_sim")
        self.assertEqual(Path(out["pythonpath"][0]), PLUGIN)
        self.assertIn("--disable-custom-all-reduce", out["flags"])

    def test_no_truncation(self):
        for layers in (None, 62):
            out = config.launch_overrides(server_dict(layers=layers), self.dir)
            self.assertNotIn("--json-model-override-args", out["flags"])
        self.assertIsNone(json.loads(config.launch_overrides(server_dict(layers=None), self.dir)["env"]["OKC_LAB_SIM"])["layers"])

    def test_missing_config_json(self):
        with self.assertRaisesRegex(ValueError, "config.json"):
            config.launch_overrides(server_dict(layers=8), self.dir / "absent")
        config.launch_overrides(server_dict(layers=None), self.dir / "absent")  # nothing to truncate: not needed

    def test_refused(self):
        with self.assertRaises(ValueError):
            config.launch_overrides(server_dict(live=3), self.dir)
        with self.assertRaisesRegex(ValueError, "attention kinds"):
            config.launch_overrides(server_dict(layers=3), self.dir)  # layers 0-2 are all sliding in the synthetic pattern


class TestPure(unittest.TestCase):
    def test_settings(self):
        self.assertIsNone(settings.from_env({}))
        for bad in ('{"live":3,"tp":8,"weights":"dummy"}', '{"live":1,"tp":8,"layers":3,"weights":"dummy"}',
                    '{"live":1,"tp":8,"weights":"x"}', '{"live":1,"tp":8,"weights":"dummy","extra":1}'):
            with self.assertRaises(ValueError):
                settings.parse(bad)

    def test_checkpoint_filter(self):
        drop = settings.drops_tensor
        self.assertTrue(drop("model.language_model.layers.8.mlp.experts.gate_up_proj", 8))
        self.assertTrue(drop("model.language_model.layers.61.self_attn.q_proj.weight", 8))
        self.assertFalse(drop("model.language_model.layers.7.self_attn.q_proj.weight", 8))
        self.assertFalse(drop("model.language_model.layers.80.x", None))
        for name in ("layers.9.fc.weight", "model.layers.9.fc.weight", "model.vision_tower.layers.9.attn", "lm_head.weight",
                     "model.language_model.embed_tokens.weight"):
            self.assertFalse(drop(name, 8), name)

    def test_live_ranks(self):
        self.assertEqual(groups.live_ranks(list(range(8)), 2), [0, 1])
        self.assertEqual(groups.live_ranks([5], 2), [])
        self.assertEqual(groups.live_ranks([1], 2), [1])

    def test_gather_virtual(self):
        local = torch.arange(6.0).view(2, 3) + 100
        out = torch.zeros(16, 3)
        collectives.gather_virtual(out, local, 8, 1, None)
        self.assertTrue(all(torch.equal(chunk, local) for chunk in out.view(8, 2, 3)))
        other = local + 1000
        out = torch.zeros(16, 3)
        collectives.gather_virtual(out, local, 8, 2, lambda tmp, inp: tmp.copy_(torch.cat([inp, other])))
        chunks = out.view(8, 2, 3)
        self.assertTrue(torch.equal(chunks[0], local) and torch.equal(chunks[1], other))
        self.assertTrue(all(torch.equal(chunks[i], local) for i in range(2, 8)))

    def test_reduce_scatter_virtual(self):
        data = torch.arange(32.0).view(8, 4)
        out = torch.zeros(4)
        collectives.reduce_scatter_virtual(out, data.clone(), 8, 3, 1, None)
        self.assertTrue(torch.equal(out, data[3]))
        collectives.reduce_scatter_virtual(out, data.clone(), 8, 3, 2, lambda t: t.mul_(2))
        self.assertTrue(torch.equal(out, 2 * data[3]))
        with self.assertRaises(ValueError):
            collectives.reduce_scatter_virtual(out, torch.zeros(5), 8, 0, 1, None)

    def test_tile_objects(self):
        self.assertEqual(collectives.tile_objects(["a", "b"], 8, "a"), ["a", "b"] + ["a"] * 6)
        self.assertEqual(collectives.tile_objects(["a"], 3, "a"), ["a"] * 3)

    def test_dummy_params(self):
        def build():
            module = torch.nn.Module()
            module.register_buffer("w13_weight_scale", torch.full((4, 4), 0.0, dtype=torch.float32).to(torch.float8_e4m3fn))
            module.register_buffer("gate_up_proj_input_scale", torch.full((4,), 1e-4))
            module.register_buffer("w13_weight_scale_2", torch.full((4,), 1.0))
            module.register_buffer("w13_weight", torch.zeros(4, 8, dtype=torch.uint8))
            module.register_buffer("gate_up_proj", torch.zeros(4, 8, dtype=torch.uint8))
            module.register_buffer("g_idx", torch.zeros(4, dtype=torch.int32))
            return module

        first, second = build(), build()
        self.assertEqual(dummy.fix_dummy_params(first), {"fp8_scale": 1, "neutral": 2, "fp4_bytes": 2})
        dummy.fix_dummy_params(second)
        self.assertTrue(bool((first.w13_weight_scale.float() == dummy.FP8_SCALE).all()))
        self.assertTrue(bool((first.gate_up_proj_input_scale == 1.0).all()))
        self.assertTrue(torch.equal(first.w13_weight, second.w13_weight))  # same bytes on every launch
        self.assertGreater(int(first.w13_weight.max()), 0)
        self.assertGreater(int(first.gate_up_proj.max()), 0)
        self.assertFalse(torch.equal(first.w13_weight, first.gate_up_proj))  # each parameter has its own bytes
        self.assertTrue(bool((first.g_idx == 0).all()))  # integer indices are not touched

    def test_filtered_safe_open(self):
        class Handle:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def keys(self):
                return ["model.language_model.layers.3.a", "model.language_model.layers.9.a", "lm_head.weight"]

            def get_tensor(self, name):
                return name

        with model.FilteredSafeOpen(Handle(), 8) as handle:
            self.assertEqual(handle.keys(), ["model.language_model.layers.3.a", "lm_head.weight"])
            self.assertEqual(handle.get_tensor("lm_head.weight"), "lm_head.weight")

    def test_preflight(self):
        ns = types.SimpleNamespace
        cfg = settings.Settings(live=1, tp=8, layers=None, weights="dummy")
        parallel = ns(tp_size=8, moe_ep_size=8, pp_size=1, attn_dp_size=1, enable_tp_lm_head_all_to_all=False)
        exec_ = ns(moe=ns(moe_a2a_backend="none"),
                   comm=ns(disable_custom_all_reduce=True, enable_mscclpp=False, enable_torch_symm_mem=False, enable_symm_mem=False,
                           flashinfer_allreduce_fusion_backend=None))
        args = (cfg, parallel, exec_, ns(enable_prefill_delayer=False), ns(load_format="dummy"))
        self.assertEqual(preflight.problems(*args), [])
        exec_.comm.disable_custom_all_reduce = False
        self.assertEqual(len(preflight.problems(*args)), 1)
        self.assertEqual(len(preflight.problems(*args[:4], ns(load_format="auto"))), 2)


if __name__ == "__main__":
    unittest.main()
