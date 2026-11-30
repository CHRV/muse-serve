"""Tests of loadgen, compare and profile against a fake local server. CPU only, stdlib only, no network.

    python3 tools/lab/tests/test_measure.py          # from the repo root; the system python3 is enough

(`aiohttp` and `transformers` are importable in neither the system python3 nor work/.venv_cu13: loadgen uses the
standard library only, and its tokenizer path is tested with a fake counter.)
"""

import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REMOTE = HERE.parent / "remote"
PIN = HERE.parents[2] / "work/out_ab/stock_pin/python/sglang"
sys.path.insert(0, str(HERE))


def load(name):  # by path, so the tests do not depend on sys.path
    spec = importlib.util.spec_from_file_location(f"lab_{name}", REMOTE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


loadgen, compare_mod, profile = load("loadgen"), load("compare"), load("profilers")
from fake_server import Fake


def workload(**kw):
    w = {"users": [1], "turns": 3, "first_tokens": 200, "turn_tokens": 30, "max_new_tokens": 12, "api": "generate", "seed": 7}
    return {**w, **kw}


def go(server, out, **kw):
    return loadgen.run(server.url, workload(**kw), None, out)


def fake_bin(directory, **scripts):
    for name, body in scripts.items():
        path = Path(directory) / name
        path.write_text("#!/bin/bash\n" + body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return directory


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)


class Prompts(Case):
    def pieces(self, load=0, users=2, user=0, salt="", **kw):
        w = workload(**kw)
        return loadgen.build_pieces(w, load, users, user, loadgen.id_pool(None), None, salt)

    def test_deterministic_and_distinct(self):
        a = self.pieces()
        self.assertEqual(a, self.pieces())
        self.assertNotEqual(a[0][loadgen.SHARED_PREFIX_TOKENS:], self.pieces(user=1)[0][loadgen.SHARED_PREFIX_TOKENS:])
        self.assertNotEqual(a[1], self.pieces(load=1)[1])  # a new load is a new conversation
        self.assertNotEqual(a[1], self.pieces(salt="x")[1])
        self.assertEqual(a[0][:loadgen.SHARED_PREFIX_TOKENS], self.pieces(user=1)[0][:loadgen.SHARED_PREFIX_TOKENS])

    def test_exact_lengths_and_safe_ids(self):
        (self.tmp / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 600}}))
        (self.tmp / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": 100}, {"id": 101}]}))
        pool = loadgen.id_pool(self.tmp)
        self.assertEqual((min(pool), max(pool)), (60, 539))
        self.assertTrue({100, 101}.isdisjoint(pool))
        pieces = loadgen.build_pieces(workload(turns=4), 0, 1, 0, pool, None, "")
        self.assertEqual([len(p) for p in pieces], [200, 30, 30, 30])
        self.assertTrue(all(i in set(pool) for p in pieces for i in p))

    def test_chat_text_length(self):
        for count in (lambda t: len(t.split()), lambda t: len(t) // 4):  # words, and a fake tokenizer: 4 characters a token
            text = loadgen.text_of_length(loadgen.random.Random(1), 5000, count)
            self.assertLessEqual(abs(count(text) - 5000), 10)
        fallback, mode = loadgen.make_counter(None)
        self.assertEqual(mode, "words_per_token")
        self.assertLessEqual(abs(fallback(loadgen.text_of_length(loadgen.random.Random(1), 777, fallback)) - 777), 2)


class Generate(Case):
    def test_conversation_growth_and_cache(self):
        with Fake() as server:
            res = go(server, self.tmp, users=[2])
        reqs = res["loads"][0]["requests"]
        self.assertEqual(len(reqs), 6)
        self.assertTrue((self.tmp / "loadgen.json").exists())
        for r in reqs:
            self.assertEqual((r["output_tokens"], r["length_ok"], r["status"], r["error"]), (12, True, 200, None))
            self.assertEqual(r["prompt_tokens"], 200 + (r["turn"] - 1) * (30 + 12))  # history = prompts + answers
            if r["turn"] == 1:  # nothing but the shared prefix of an earlier user
                self.assertLessEqual(r["cached_tokens"], loadgen.SHARED_PREFIX_TOKENS)
            else:
                self.assertEqual(r["cached_tokens"], 200 + (r["turn"] - 2) * 42)  # the previous prompt is reused
            self.assertEqual(len(r["chunk_t"]), 3)
            self.assertEqual(r["chunk_tokens"], [4, 8, 12])
        s = res["loads"][0]["summary"]
        self.assertEqual((s["requests"], s["output_tokens"], s["errors"], s["wrong_length"]), (6, 72, 0, 0))
        self.assertAlmostEqual(s["cache_hit_rate_later_turns"], (200 + 242) * 2 / ((242 + 284) * 2))

    def test_incremental_and_cumulative_streams_agree(self):
        with Fake(incremental=True) as a, Fake(incremental=False) as b:
            ids = [[r["output_ids"] for r in go(s, self.tmp)["loads"][0]["requests"]] for s in (a, b)]
        self.assertEqual(ids[0], ids[1])
        self.assertTrue(all(len(x) == 12 for x in ids[0]))

    def test_same_spec_same_tokens_and_loads_do_not_share_cache(self):
        with Fake() as server:
            one = go(server, self.tmp, users=[1, 1])
            two = go(server, self.tmp, users=[1, 1])
        a, b = one["loads"]
        self.assertEqual(a["requests"][0]["cached_tokens"], 0)
        self.assertEqual(b["requests"][0]["cached_tokens"], loadgen.SHARED_PREFIX_TOKENS)  # only the shared prefix of load 1
        self.assertNotEqual(a["requests"][0]["output_ids"], b["requests"][0]["output_ids"])
        self.assertEqual([r["output_ids"] for r in one["loads"][0]["requests"]], [r["output_ids"] for r in two["loads"][0]["requests"]])

    def test_ttft_and_streaming_times(self):
        with Fake(ttft_delay=0.2, chunk_delay=0.05) as server:
            res = go(server, self.tmp, turns=2)
        for r in res["loads"][0]["requests"]:
            self.assertGreaterEqual(r["ttft_s"], 0.2)
            self.assertLess(r["ttft_s"], 0.6)
            self.assertGreaterEqual(r["chunk_t"][2] - r["chunk_t"][0], 0.09)  # chunks arrive as they are sent, not at the end
            self.assertGreaterEqual(r["total_s"], r["chunk_t"][-1])
        s = res["loads"][0]["summary"]
        self.assertEqual((s["ttft_first_turns_s"]["n"], s["ttft_later_turns_s"]["n"]), (1, 1))
        self.assertGreater(s["decode_tokens_per_s_per_request"]["p50"], 0)

    def test_errors_are_recorded_and_do_not_abort(self):
        with Fake(fail_every=2) as server:
            res = go(server, self.tmp, turns=4)
        reqs = res["loads"][0]["requests"]
        self.assertEqual([bool(r["error"]) for r in reqs], [False, True, False, True])
        self.assertEqual(reqs[1]["status"], 500)
        self.assertIn("injected failure", reqs[1]["error"])
        self.assertEqual(res["loads"][0]["summary"]["errors"], 2)
        self.assertEqual(res["loads"][0]["summary"]["wrong_length"], 2)

    def test_dead_server(self):
        res = loadgen.run("http://127.0.0.1:9", workload(turns=2), None, self.tmp)
        self.assertEqual([bool(r["error"]) for r in res["loads"][0]["requests"]], [True, True])


class Chat(Case):
    def test_chat_ids_text_and_growth(self):
        with Fake() as server:
            res = go(server, self.tmp, api="chat", first_tokens=300, users=[2])
        reqs = sorted(res["loads"][0]["requests"], key=lambda r: (r["user"], r["turn"]))
        for r in reqs:
            self.assertEqual((r["error"], r["output_tokens"], len(r["output_ids"]), r["finish_reason"]), (None, 12, 12, "length"))
            self.assertEqual(r["text"].split(), [f"t{i}" for i in r["output_ids"]])
            self.assertEqual(r["chunk_tokens"], [4, 8, 12])
        by_user = [reqs[:3], reqs[3:]]
        for turns in by_user:
            self.assertTrue(turns[0]["prompt_tokens"] < turns[1]["prompt_tokens"] < turns[2]["prompt_tokens"])
            self.assertLessEqual(turns[0]["cached_tokens"], 12)  # at most the shared system prompt
            self.assertGreater(turns[1]["cached_tokens"], 250)  # the first prompt is a shared prefix of the second
        self.assertNotEqual(by_user[0][0]["output_ids"], by_user[1][0]["output_ids"])


class Stats(unittest.TestCase):
    def test_percentile(self):
        self.assertEqual(loadgen.percentile([4, 1, 3, 2], 50), 2.5)
        self.assertAlmostEqual(loadgen.percentile([1, 2, 3, 4], 90), 3.7)
        self.assertEqual(loadgen.percentile([5], 90), 5)
        self.assertIsNone(loadgen.percentile([], 50))

    def test_summary(self):
        recs = [{"turn": t, "ttft_s": x, "prompt_tokens": 100, "cached_tokens": 50, "output_tokens": 10, "chunk_t": [x, x + 1],
                 "chunk_tokens": [1, 10], "error": None, "length_ok": True} for t, x in [(1, 3.0), (2, 1.0), (2, 2.0), (2, 3.0)]]
        s = loadgen.summarize(2, 4.0, recs)
        self.assertEqual(s["ttft_first_turns_s"], {"n": 1, "p50": 3.0, "p90": 3.0, "max": 3.0})
        self.assertEqual((s["ttft_later_turns_s"]["p50"], s["ttft_later_turns_s"]["max"]), (2.0, 3.0))
        self.assertAlmostEqual(s["ttft_later_turns_s"]["p90"], 2.8)
        self.assertEqual((s["output_tokens_per_s"], s["cache_hit_rate_later_turns"]), (10.0, 0.5))
        self.assertEqual(s["decode_tokens_per_s_per_request"]["p50"], 9.0)


def fake_result(rows, **wl):
    """rows: (users, tokens/s, ttft first p50, p90, later p50, p90, ids)."""
    loads = []
    for users, tps, f50, f90, l50, l90, ids in rows:
        summary = {"output_tokens_per_s": tps, "ttft_first_turns_s": {"p50": f50, "p90": f90}, "ttft_later_turns_s": {"p50": l50, "p90": l90},
                   "errors": 0, "wrong_length": 0}
        reqs = [{"user": 0, "turn": 1, "output_ids": ids, "text": ""}]
        loads.append({"users": users, "summary": summary, "requests": reqs})
    return {"workload": workload(**wl), "loads": loads}


class Compare(Case):
    def test_real_runs_equal_and_flip(self):
        with Fake() as a, Fake() as b, Fake(flip_min_prompt=240) as c:
            stock, same, flipped = (go(s, self.tmp / n) for s, n in ((a, "a"), (b, "b"), (c, "c")))
        r = compare_mod.compare(stock, same)
        self.assertTrue(r["tokens_equal"])
        self.assertTrue(r["loads"][0]["single_user"])
        self.assertIsNone(r["first_mismatch"])
        r = compare_mod.compare(stock, flipped)
        self.assertFalse(r["tokens_equal"])
        self.assertEqual(r["loads"][0]["mismatching_requests"], 2)  # turns 2 and 3 (prompt >= 240)
        first = r["first_mismatch"]
        self.assertEqual((first["load"], first["user"], first["turn"], first["position"]), (0, 0, 2, 2))
        self.assertEqual(first["patch"], first["stock"] + 1)

    def test_ratios_rule_and_geomean(self):
        stock = fake_result([(1, 100.0, 1.0, 2.0, 0.5, 1.0, [1, 2]), (4, 200.0, 1.0, 2.0, 0.5, 1.0, [1, 2])])
        patch = fake_result([(1, 200.0, 1.0, 2.0, 0.5, 2.0, [1, 2]), (4, 100.0, 1.0, 2.0, 0.5, 2.5, [1, 2])])
        r = compare_mod.compare(stock, patch)
        self.assertEqual(r["loads"][0]["ratios_patch_over_stock"]["output_tokens_per_s"], 2.0)
        self.assertEqual(r["loads"][1]["ratios_patch_over_stock"]["ttft_later_p90"], 2.5)
        self.assertTrue(r["loads"][0]["ttft_later_p90_within_2x"])  # exactly 2x is allowed
        self.assertFalse(r["loads"][1]["ttft_later_p90_within_2x"])
        self.assertFalse(r["ttft_later_p90_within_2x_all_loads"])
        self.assertAlmostEqual(r["rig_number_not_a_score"]["geomean_output_tokens_per_s_ratio"], 1.0)
        self.assertEqual([x["single_user"] for x in r["loads"]], [True, False])

    def test_workload_mismatch_is_an_error_entry(self):
        r = compare_mod.compare(fake_result([(1, 1.0, 1, 1, 1, 1, [1])], seed=1), fake_result([(1, 1.0, 1, 1, 1, 1, [1])], seed=2))
        self.assertIn("workloads differ", r["error"])
        self.assertEqual(r["differences"], {"seed": [1, 2]})

    def test_text_fallback_and_missing_requests(self):
        a, b = fake_result([(1, 1.0, 1, 1, 1, 1, [])]), fake_result([(1, 1.0, 1, 1, 1, 1, [])])
        a["loads"][0]["requests"][0]["text"], b["loads"][0]["requests"][0]["text"] = "abcd", "abXd"
        r = compare_mod.compare(a, b)
        self.assertEqual((r["first_mismatch"]["position"], r["first_mismatch"]["compared_by"]), (2, "text"))
        b["loads"][0]["requests"] = []
        self.assertEqual(compare_mod.compare(a, b)["loads"][0]["mismatching_requests"], 1)


class Profile(Case):
    def path(self, bin_dir):
        old = os.environ["PATH"]
        os.environ["PATH"] = f"{bin_dir}:{old}"
        self.addCleanup(os.environ.__setitem__, "PATH", old)

    def test_gpu_mem(self):
        counter = self.tmp / "n"
        counter.write_text("0")
        body = f'n=$(( $(cat {counter}) + 1 )); echo $n > {counter}; echo "0, $((1000 + n))"; echo "1, $((2000 - n))"\n'
        self.path(fake_bin(self.tmp, **{"nvidia-smi": body}))
        h = profile.start(["gpu_mem"], {"pid": os.getpid(), "pgid": None, "port": 1, "log": "x"}, self.tmp)
        time.sleep(1.4)
        r = profile.stop(h)["gpu_mem"]
        self.assertTrue(r["available"])
        self.assertGreaterEqual(r["series_length"], 3)
        self.assertEqual(r["gpus"]["0"]["peak_mib"], 1000 + r["series_length"])
        self.assertEqual(r["gpus"]["1"]["peak_mib"], 1999)
        self.assertEqual(len(json.loads((self.tmp / "gpu_mem.json").read_text())), r["series_length"])

    def test_gpu_mem_missing_binary_is_reported(self):
        old = os.environ["PATH"]
        os.environ["PATH"] = str(self.tmp)
        self.addCleanup(os.environ.__setitem__, "PATH", old)
        r = profile.stop(profile.start(["gpu_mem", "pyspy"], {"pid": os.getpid(), "pgid": None, "port": 1, "log": "x"}, self.tmp))
        self.assertFalse(r["gpu_mem"]["available"])
        self.assertFalse(r["pyspy"]["available"])
        self.assertIn("py-spy", r["pyspy"]["error"])

    def test_pyspy_with_fake_binary(self):
        body = ('args="$*"; while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done; echo "$args" > "$out.args"\n'
                'trap \'echo "{}" > "$out"; exit 0\' INT\nwhile true; do sleep 0.1; done\n')
        self.path(fake_bin(self.tmp, **{"py-spy": body}))
        child = subprocess.Popen(["sleep", "30"])
        self.addCleanup(lambda: (child.kill(), child.wait()))
        h = profile.start(["pyspy"], {"pid": os.getpid(), "pgid": None, "port": 1, "log": "x"}, self.tmp)
        r = profile.stop(h)["pyspy"]
        self.assertTrue(r["available"], r)
        self.assertEqual(r["pid"], child.pid)
        self.assertIn(f"--pid {child.pid} ", (self.tmp / "pyspy.speedscope.json.args").read_text())
        self.assertEqual(r["exit_code"], 0)

    def test_pyspy_refused_is_reported(self):
        self.path(fake_bin(self.tmp, **{"py-spy": 'echo "Permission denied (os error 13)" >&2; exit 1\n'}))
        child = subprocess.Popen(["sleep", "30"])
        self.addCleanup(lambda: (child.kill(), child.wait()))
        r = profile.stop(profile.start(["pyspy"], {"pid": os.getpid(), "pgid": None, "port": 1, "log": "x"}, self.tmp))["pyspy"]
        self.assertFalse(r["available"])
        self.assertIn("Permission denied", r["error"])

    def test_find_scheduler_by_title_and_by_cpu(self):
        proc = self.tmp / "proc"

        def add(pid, ppid, title, cpu=0):
            d = proc / str(pid)
            d.mkdir(parents=True)
            (d / "stat").write_text(f"{pid} (python3) S {ppid} {ppid} 0 0 0 0 0 0 0 0 {cpu} 1 0 0")
            (d / "cmdline").write_bytes(title.encode().replace(b" ", b"\0"))

        add(100, 1, "python -m sglang.launch_server")
        add(101, 100, "sglang::scheduler_TP1_EP1", cpu=900)
        add(102, 100, "sglang::scheduler_TP0_EP0", cpu=5)
        add(103, 100, "sglang::detokenizer", cpu=500)
        add(104, 102, "sglang::scheduler_TP10_EP2")
        profile.PROC = proc
        self.addCleanup(setattr, profile, "PROC", Path("/proc"))
        self.assertEqual(profile.find_scheduler({"pid": 100, "pgid": None})[:2], (102, "sglang::scheduler_TP0_EP0"))
        shutil.rmtree(proc / "102")
        self.assertEqual(profile.find_scheduler({"pid": 100, "pgid": None})[2], "fallback: the child with the most CPU time")  # TP10 is not rank 0
        self.assertEqual(profile.find_scheduler({"pid": 100, "pgid": None})[0], 101)

    def test_timing_and_step_values(self):
        log = self.tmp / "server.log"
        log.write_text("[2026-11-16 10:00:00 TP0] Decode batch, #running-req: 9, #token: 1, token usage: 0.1, gen throughput (token/s): 1.0, #queue-req: 0\n")
        step = [("Step timing: draft verify, 8 tokens: context 1: 0.500 ms a replay (slowest block 0.600); "
                 "context 16384: 1.200 ms a replay (slowest block 1.300)"),
                "Step timing: target verify, 8 tokens, context 1: one eager step ran 120 kernels for 3.500 ms",
                "Step timing: target verify, 8 tokens, context 1: 40.0% 1.400 ms x62 marlin_kernel | 10.0% 0.350 ms x62 attn"]
        with Fake() as server:
            session = {"pid": os.getpid(), "pgid": None, "port": server.server_address[1], "log": str(log)}
            h = profile.start(["timing", "step"], session, self.tmp)
            go(server, self.tmp / "lg")
            decode = "Decode batch, #running-req: {}, #token: 100, token usage: 0.20, {}gen throughput (token/s): 200.50, #queue-req: 2"
            prefill = ("Prefill batch, #new-seq: 1, #new-token: 16384, #cached-token: 0, token usage: 0.0, #running-req: 0, #queue-req: 3, "
                       "#pending-token: 0, cuda graph: False, input throughput (token/s): 40000.00")
            lines = ["[2026-11-16 10:01:00 TP0] " + decode.format(4, "accept len: 3.50, accept rate: 0.5, cuda graph: True, "),
                     "[2026-11-16 10:01:01 TP1] " + decode.format(99, ""), "[2026-11-16 10:01:02 TP0] " + prefill, *step]
            with log.open("a") as f:
                f.write("\n".join(lines) + "\n")
            r = profile.stop(h)
        t = r["timing"]
        self.assertEqual(t["metrics"]["counters"]["generation_tokens_total"], 36)
        self.assertEqual(t["metrics"]["histograms"]["time_to_first_token_seconds"]["count"], 3)
        self.assertEqual(t["server_log"]["decode"]["lines"], 1)  # only the lines of the load, only rank 0
        self.assertEqual(t["server_log"]["decode"]["running"]["max"], 4)
        self.assertEqual(t["server_log"]["decode"]["accept_len"]["mean"], 3.5)
        self.assertEqual(t["server_log"]["prefill"]["new_tokens"]["max"], 16384)
        s = r["step"]
        self.assertTrue(s["found"])
        self.assertEqual(s["replays"]["draft/8"]["16384"]["ms"], 1.2)
        self.assertEqual((s["eager"]["target/8"]["kernels"], s["eager"]["target/8"]["top"][0]["name"]), (120, "marlin_kernel"))

    def test_metrics_unavailable_is_reported(self):
        log = self.tmp / "log"
        log.write_text("")
        h = profile.start(["timing"], {"pid": 1, "pgid": None, "port": 9, "log": str(log)}, self.tmp)
        r = profile.stop(h)["timing"]
        self.assertFalse(r["metrics"]["available"])
        self.assertIn("enable-metrics", r["metrics"]["error"])

    def test_quantile(self):
        self.assertAlmostEqual(profile.quantile([(1.0, 0), (2.0, 10), (float("inf"), 10)], 0.5), 1.5)
        self.assertIsNone(profile.quantile([(1.0, 0)], 0.5))

    def toy_tree(self):
        tree = self.tmp / "tree" / "python"
        (tree / "sglang").mkdir(parents=True)
        (tree / "sglang" / "mod.py").write_text("a = 1\nb = 2\nc = 3\n")
        files = self.tmp / "files"
        files.mkdir()
        (files / "step_timing.diff").write_text(
            "diff --git a/python/sglang/mod.py b/python/sglang/mod.py\n--- a/python/sglang/mod.py\n+++ b/python/sglang/mod.py\n"
            "@@ -1,3 +1,4 @@\n a = 1\n b = 2\n+timing = True\n c = 3\n")
        return tree, files

    def test_step_overlay_applies_conflicts_and_refuses_stock(self):
        tree, files = self.toy_tree()
        r = profile.pre_launch(["step"], tree, files, self.tmp)
        self.assertTrue(r["profiles"]["step"]["applied"], r)
        self.assertIn("timing = True", (tree / "sglang" / "mod.py").read_text())
        self.assertEqual((r["env"], r["wrap"]), ({}, []))
        again = profile.pre_launch(["step"], tree, files, self.tmp)["profiles"]["step"]  # already applied: reported, not raised
        self.assertFalse(again["applied"])
        (tree / "sglang" / "mod.py").write_text("a = 1\nb = 5\nc = 3\n")
        conflict = profile.pre_launch(["step"], tree, files, self.tmp)["profiles"]["step"]
        self.assertTrue(conflict["conflict"] and not conflict["applied"])
        self.assertEqual((tree / "sglang" / "mod.py").read_text(), "a = 1\nb = 5\nc = 3\n")  # nothing half-applied
        os.environ["OKC_LAB_ROOT"] = str(self.tmp / "lab")
        self.addCleanup(os.environ.pop, "OKC_LAB_ROOT", None)
        shared = self.tmp / "lab" / "stock"
        shutil.copytree(tree, shared)
        refused = profile.pre_launch(["step"], shared, files, self.tmp)["profiles"]["step"]
        self.assertFalse(refused["applied"])
        self.assertIn("refusing", refused["error"])
        self.assertNotIn("timing", (shared / "sglang" / "mod.py").read_text())
        self.assertFalse(profile.pre_launch(["step"], self.tmp / "nothing", files, self.tmp)["profiles"]["step"]["applied"])

    @unittest.skipUnless(PIN.is_dir(), "stock pin not present")
    def test_real_step_timing_diff_applies_on_the_pin(self):
        tree = self.tmp / "python"
        for rel in ("srt/managers/scheduler.py", "srt/model_executor/runner/decode_cuda_graph_runner.py"):
            (tree / "sglang" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(PIN / rel, tree / "sglang" / rel)
        # the diff also needs only these two files: its third file is new
        files = HERE.parents[2] / "patches"
        r = profile.pre_launch(["step"], tree, files, self.tmp)["profiles"]["step"]
        self.assertTrue(r["applied"], r)
        self.assertTrue((tree / "sglang/srt/model_executor/runner/step_timing.py").is_file())

    def test_nsys(self):
        old = os.environ["PATH"]
        self.addCleanup(os.environ.__setitem__, "PATH", old)
        os.environ["PATH"] = str(self.tmp)
        self.assertEqual(profile.pre_launch(["nsys"], self.tmp, self.tmp, self.tmp / "o"), {"env": {}, "wrap": [], "profiles": {"nsys": {"available": False}}})
        fake_bin(self.tmp, nsys="exit 0\n")
        r = profile.pre_launch(["nsys", "gpu_mem"], self.tmp, self.tmp, self.tmp / "o")
        self.assertEqual(r["wrap"][:2], [str(self.tmp / "nsys"), "profile"])
        self.assertIn(str(self.tmp / "o" / "nsys"), r["wrap"])
        self.assertEqual(r["profiles"]["nsys"]["available"], True)


if __name__ == "__main__":
    unittest.main(verbosity=1)
