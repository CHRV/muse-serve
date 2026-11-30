"""CPU tests of the plugin's hook table, hook functions, installation and discovery (see test_sim.py for how to run).

The stock tree does not import on this CPU environment (missing packages such as orjson), so hook targets are
checked with `ast` on the source files, and the real HookRegistry is loaded from its file.
"""

import ast
import importlib.metadata
import importlib.util
import subprocess
import sys
import types
import unittest
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
PLUGIN = LAB / "remote" / "sim" / "plugin"
STOCK = LAB.parents[1] / "work" / "out_ab" / "stock_pin" / "python"
if str(PLUGIN) not in sys.path:
    sys.path.insert(0, str(PLUGIN))

import torch
from okc_lab_sim import comm, model, registry, settings


class TestHooks(unittest.TestCase):
    def tables(self):
        for live in (1, 2):
            for layers in (None, 8):
                for weights in ("dummy", "real"):
                    yield settings.Settings(live=live, tp=8, layers=layers, weights=weights)

    def test_hook_functions_with_fake_originals(self):
        by_name = {h.target.rsplit(".", 1)[-1]: h.fn for h in comm.hooks(settings.Settings(1, 8, None, "dummy"))}
        self.assertEqual(by_name["_calculate_rank_ranges"]((range(1), range(8), 1, 8), 0), (range(1), range(1), 1, 8))
        self.assertEqual(by_name["init_distributed_environment"](world_size=8, rank=1), ((), {"world_size": 1, "rank": 1}))
        self.assertEqual(by_name["_all_reduce_in_place"](lambda *a: self.fail("called"), object(), None), None)
        t = torch.ones(2)
        self.assertIsNot(by_name["_all_reduce_out_place"](lambda *a: self.fail("called"), object(), t, "auto"), t)
        self.assertIs(by_name["broadcast"](lambda *a: self.fail("called"), object(), t, 0), t)
        with self.assertRaises(NotImplementedError):
            by_name["_all_to_all_single"](object(), t, t)
        two = {h.target.rsplit(".", 1)[-1]: h.fn for h in comm.hooks(settings.Settings(2, 8, None, "dummy"))}
        self.assertEqual(two["_all_reduce_in_place"](lambda s, x: "real", object(), t), "real")
        self.assertEqual(two["broadcast"](lambda s, x, src: "real", object(), t, 0), "real")

    def test_coordinator_init_forces_communicators(self):
        seen = {}
        real_new_group = torch.distributed.new_group

        def original(self, group_ranks, local_rank, torch_distributed_backend, use_pynccl, use_mscclpp, use_custom_allreduce,
                     use_torch_symm_mem_all_reduce, use_hpu_communicator, use_xpu_communicator,
                     use_message_queue_broadcaster=False, group_name=None):
            seen.update(locals())
            seen["new_group_is_filtered"] = torch.distributed.new_group is not real_new_group

        for live, pynccl in ((1, False), (2, True)):
            fn = {h.target: h.fn for h in comm.hooks(settings.Settings(live, 8, None, "dummy"))}[f"{comm.GC}.__init__"]
            fn(original, object(), [list(range(8))], 0, "nccl", True, True, True, True, True, True, True, "tp")
            self.assertEqual((seen["use_pynccl"], seen["use_mscclpp"], seen["use_custom_allreduce"]), (pynccl, False, False))
            self.assertEqual((seen["use_torch_symm_mem_all_reduce"], seen["use_message_queue_broadcaster"]), (False, False))
            self.assertTrue(seen["new_group_is_filtered"])
            self.assertIs(torch.distributed.new_group, real_new_group)  # restored
            self.assertEqual(seen["group_name"], "tp")

    def test_override_stays_off_the_draft(self):
        calls = []

        def get_config(model, trust_remote_code, revision=None, model_override_args=None, **kw):
            calls.append((model, model_override_args))
            return types.SimpleNamespace(model_type="muse_spark" if model == "target" else "dflash")

        sim = {"text_config": {"num_hidden_layers": 8}, "other": 1}
        model.target_only_override(get_config, ("target", False), {"model_override_args": sim})
        self.assertEqual(calls[-1], ("target", sim))
        model.target_only_override(get_config, ("draft", False), {"model_override_args": sim})
        self.assertEqual(calls[-1], ("draft", {"other": 1}))
        model.target_only_override(get_config, ("draft", False), {"model_override_args": {"text_config": {}}})
        self.assertEqual(calls[-1], ("draft", None))

    def test_multimem_is_disabled(self):
        seen = {}

        def original(self, max_tokens, *, enabled=True, skip_entry_sync=False):
            seen.update(enabled=enabled, skip=skip_entry_sync)

        fn = {h.target.rsplit(".", 2)[-2]: h.fn for h in comm.hooks(settings.Settings(2, 8, None, "dummy"))}["MultimemAllGatherer"]
        fn(original, object(), 128, enabled=True, skip_entry_sync=True)
        self.assertEqual(seen, {"enabled": False, "skip": True})

    def test_targets_are_unique_and_registered_by_kind(self):
        for cfg in self.tables():
            table = comm.hooks(cfg) + model.hooks(cfg)
            targets = [h.target for h in table]
            self.assertEqual(len(targets), len(set(targets)), cfg)
            self.assertLessEqual({h.kind for h in table}, {"before", "after", "around", "replace"})
            self.assertEqual(any("initialize_dummy_weights" in t for t in targets), cfg.weights == "dummy")
            self.assertEqual("safetensors.safe_open" in targets, cfg.layers is not None and cfg.weights == "real")

    def test_every_target_exists_in_the_stock_tree(self):
        seen = 0
        for cfg in self.tables():
            for hook in comm.hooks(cfg) + model.hooks(cfg):
                if hook.target.startswith("safetensors."):
                    continue
                self.assertTrue(ast_has(hook.target), hook.target)
                seen += 1
        self.assertGreater(seen, 20)

    def test_cited_stock_lines_exist(self):
        for cfg in self.tables():
            for hook in comm.hooks(cfg) + model.hooks(cfg):
                first = True
                for cite in hook.relies:
                    path, line = cite.rsplit(":", 1)
                    lines = (STOCK / "sglang" / path).read_text().splitlines()
                    self.assertLessEqual(int(line), len(lines), cite)
                    if first:  # the first citation is the definition or the call that the hook is about
                        self.assertIn(hook.target.rsplit(".", 1)[-1], lines[int(line) - 1], f"{hook.target} {cite}")
                    first = False


def module_file(dotted):
    """Longest prefix of `dotted` that is a module of the stock tree: (path, rest)."""
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        base = STOCK.joinpath(*parts[:cut])
        for candidate in (base.with_suffix(".py"), base / "__init__.py"):
            if candidate.is_file():
                return candidate, parts[cut:]
    return None, parts


def ast_has(dotted):
    path, rest = module_file(dotted)
    if path is None:
        return False
    body = ast.parse(path.read_text()).body
    for name in rest:
        found = [n for n in body if getattr(n, "name", None) == name]
        found += [t for n in body if isinstance(n, ast.Assign) for t in n.targets if getattr(t, "id", None) == name]
        if not found:
            return False
        body = found[0].body if isinstance(found[0], ast.ClassDef) else []
    return True


def load_registry_module():
    spec = importlib.util.spec_from_file_location("hook_registry_copy", STOCK / "sglang/srt/plugins/hook_registry.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["hook_registry_copy"] = module
    spec.loader.exec_module(module)
    return module


class TestInstallAndDiscovery(unittest.TestCase):
    def setUp(self):
        self.hr = load_registry_module()
        self.hr.HookRegistry.reset()
        fake = types.ModuleType("okc_fake_target")

        class Thing:
            def method(self, x):
                return x + 1

        fake.Thing = Thing
        sys.modules["okc_fake_target"] = fake
        self.Thing = Thing

    def tearDown(self):
        self.hr.HookRegistry.reset()
        sys.modules.pop("okc_fake_target", None)

    def install(self, hooks):
        registry.install(hooks, self.hr.HookRegistry, self.hr.HookType)

    def test_applies_and_wraps(self):
        hook = registry.Hook("okc_fake_target.Thing.method", "around", lambda orig, self, x: orig(self, x) * 10, ("x:1",))
        self.install([hook])
        self.assertEqual(self.Thing().method(1), 20)

    def test_missing_target_is_fatal_and_names_it(self):
        good = registry.Hook("okc_fake_target.Thing.method", "before", lambda *a, **k: None, ())
        bad = registry.Hook("okc_fake_target.Thing.nope", "around", lambda o, *a: None, ())
        with self.assertRaises(SystemExit) as caught:
            self.install([good, bad])
        self.assertIn("okc_fake_target.Thing.nope", str(caught.exception))
        self.assertEqual(self.Thing().method(1), 2)  # nothing was applied
        with self.assertRaises(SystemExit):
            self.install([registry.Hook("no_such_module.f", "after", lambda r: r, ())])

    def test_unapplied_hook_is_fatal(self):
        bad = registry.Hook("okc_fake_target.Thing", "around", lambda o: None, ())  # a class takes REPLACE only: apply_hooks swallows it
        with self.assertRaisesRegex(SystemExit, "not applied"):
            self.install([bad])

    def test_discovery_and_noop_without_env(self):
        found = [ep for ep in importlib.metadata.entry_points(group="sglang.srt.plugins") if ep.name == "okc_lab_sim"]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].value, "okc_lab_sim:load")
        self.assertEqual(found[0].dist.name, "okc_lab_sim")
        self.assertTrue(callable(found[0].load()))
        code = "import os,sys; os.environ.pop('OKC_LAB_SIM', None); import okc_lab_sim; okc_lab_sim.load(); " \
               "assert not {'sglang', 'torch', 'okc_lab_sim.install'} & set(sys.modules), sorted(sys.modules)"
        done = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(PLUGIN)!r}); {code}"],
                              check=False, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
