"""End to end on this machine, no Modal, no GPU, no network: python3 tools/lab/tests/test_integration.py

The real client builds the bundle and the task, the real executor unpacks and forks the real entry, which uses the
real sim.config, loadgen, compare and profilers. Only the server is fake (tests/fake_server.py behind a launcher that
accepts the sglang flags), and the stock tree is a three-line module.
"""

import contextlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import executor
import lab
import test_plumbing as tp

LAUNCHER = f"""
import os, sys
sys.path.insert(0, {str(HERE)!r})
import fake_server as fs
port = int(sys.argv[sys.argv.index("--port") + 1])
print("fake argv:", " ".join(sys.argv[1:]), flush=True)
print("OKC_LAB_SIM=" + os.environ.get("OKC_LAB_SIM", ""), "PYTHONPATH=" + os.environ.get("PYTHONPATH", ""), flush=True)
print("okc_lab_sim: pid 0, settings fake", flush=True)
print("[2026-11-16 00:00:01] Engine startup timings (s): load_weight=1.50, scheduler_e2e=9.0, cuda_graph={{prefill=2.0}}", flush=True)
class H(fs.Handler):
    def do_GET(self):
        if self.path != "/health":
            return super().do_GET()
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
fs.Fake(port=port, handler=H).serve_forever()
"""
LAYER_KINDS = ["full_attention", "sliding_attention"] * 31


def write_model_config(root):
    text = {"num_hidden_layers": 62, "layer_types": LAYER_KINDS, "layer_rope_theta": [1.0] * 62, "mlp_layer_types": ["moe"] * 62}
    (root / "data/models/target/config.json").write_text(json.dumps({"model_type": "muse_spark", "vocab_size": 5000, "text_config": text}))


def run_client(root, argv):
    """lab.py's own request for `argv`, executed by the executor inside the fake container root."""
    args = lab.parser().parse_args(argv)
    bundle, task, files, gpus = lab.request(args, "run", args.patch)
    result = executor.execute(bundle, task, files)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        lab.summarize(task, result)
    return task, result, out.getvalue(), gpus


def test_run_patch_against_stock_with_the_real_modules():
    with tp.lab_root(fake_server=True) as root:
        (root / "fake_server.py").write_text(LAUNCHER)
        write_model_config(root)
        patch = root / "patch.diff"
        patch.write_text(tp.PATCH)
        common = ["--users", "1,2", "--turns", "2", "--first-tokens", "300", "--turn-tokens", "40", "--max-new-tokens", "12",
                  "--api", "generate", "--limit", "120"]  # fmt: skip
        task, result, summary, gpus = run_client(root, ["run", str(patch), "--gpus", "2", "--layers", "8", "--baseline", "fresh",
                                                        "--profile", "gpu_mem", *common])  # fmt: skip
        assert result["ok"], result
        assert gpus == 2 and task["server"]["live"] == 2 and result["warm_ok"] is True
        comparison = result["comparison"]
        assert comparison["tokens_equal"] and [x["users"] for x in comparison["loads"]] == [1, 2], comparison
        assert all(x["ratios_patch_over_stock"]["output_tokens_per_s"] > 0 for x in comparison["loads"])
        loads = result["loadgen"]["patch"]["loads"]
        assert [x["users"] for x in loads] == [1, 2] and "requests" not in loads[0] and loads[0]["summary"]["errors"] == 0
        assert set(result["profile"]) >= {"timing", "gpu_mem"}  # a missing nvidia-smi is reported, not raised
        log = (root / "data/runs" / task["run_id"] / f"server_{task['patch_sha'][:8]}.log").read_text()
        assert "--json-model-override-args" in log and '"num_hidden_layers":8' in log and "--disable-custom-all-reduce" in log
        assert '"live": 2' in log and "sim/plugin" in log and "--load-format dummy" in log and "--hicache-size 8" in log
        assert log.count("--hicache-size") == 1 and log.count("--tp-size") == 1  # lab values replace the `flags` file's
        assert "tokens_equal" in summary and "load users=1" in summary

        # same server spec, stock cached: the warm server is reused and stock is not run again
        _, second, _, _ = run_client(root, ["run", str(patch), "--gpus", "2", "--layers", "8", "--baseline", "cached", *common])
        assert second["ok"] and second["reused"] is True and second["stock_source"].startswith("cache"), second
        assert second["comparison"]["tokens_equal"]

        # another depth is another server: the session is replaced
        _, third, _, _ = run_client(root, ["run", str(patch), "--gpus", "1", "--layers", "4", "--keep", "0", *common])
        assert third["ok"] and third["reused"] is False and third["server_stop"]["stopped"], third
        assert executor.execute(lab.build_bundle(), {"op": "status", "run_id": "s", "limit": 30}, {})["running"] is False


def main():
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception:  # noqa: BLE001
                import traceback

                failed += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
