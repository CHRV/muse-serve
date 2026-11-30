"""Real multi-process test (gloo, CPU) of the group construction and the virtual-width collectives.

A world of 1 or 2 processes stands for ranks 0..live-1 of a width-8 group. The worker repeats what the stock
GroupCoordinator constructor does with its groups (one `new_group` per rank list, keep the ones that hold this
rank) under `live_new_group`, then runs the collectives with real communication over the live groups.
Run like test_sim.py.
"""

import json
import os
import socket
import subprocess
import sys
import unittest
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1] / "remote" / "sim" / "plugin"

WORKER = r"""
import datetime, json, sys
import torch
import torch.distributed as dist
from okc_lab_sim import collectives, groups

rank, live, port = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=live)
out = {"world_inside": None}

with groups.virtual_world(8):
    out["world_inside"] = dist.get_world_size()
out["world_after"] = dist.get_world_size()

mine = {}  # what GroupCoordinator keeps: for each rank list that holds this rank, (width, rank_in_group, underlying size)
with groups.live_new_group(live):
    for ranks in [list(range(8))] + [[r] for r in range(8)]:
        group = dist.new_group(ranks, backend="gloo")  # the constructor makes a device group and a cpu group like this
        if rank in ranks:
            mine[tuple(ranks)] = (len(ranks), ranks.index(rank), dist.get_world_size(group) if group is not None else None)
            if len(ranks) == 8:
                tp = group
out["groups"] = {"-".join(map(str, k)): v for k, v in mine.items()}

# all-gather at width 8: this rank's data in its slot, the other live rank's data in its slot, local data elsewhere
local = torch.full((2, 3), float(rank + 1))
real = lambda tmp, inp: dist.all_gather_into_tensor(tmp, inp, group=tp)
gathered = torch.zeros(16, 3)
collectives.gather_virtual(gathered, local, 8, live, real)
out["gather_slots"] = [float(chunk[0, 0]) for chunk in gathered.view(8, 2, 3)]

# reduce-scatter: the sum over the live ranks of this rank's chunk (width 8)
data = torch.arange(32.0).view(8, 4) + 100 * rank
scattered = torch.zeros(4)
collectives.reduce_scatter_virtual(scattered, data, 8, rank, live, lambda t: dist.all_reduce(t, group=tp))
out["scatter"] = scattered.tolist()

# object gather, barrier and a request-style broadcast on the live group
objs = [None] * live
dist.all_gather_object(objs, f"r{rank}", group=tp)
out["objects"] = collectives.tile_objects(objs, 8, f"r{rank}")
dist.monitored_barrier(group=tp, timeout=datetime.timedelta(seconds=30), wait_all_ranks=True)
size = torch.tensor([7 if rank == 0 else 0])
dist.broadcast(size, src=0, group=tp)
out["broadcast"] = int(size)
print("RESULT " + json.dumps(out))
"""


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_world(live):
    port = str(free_port())
    env = {**os.environ, "PYTHONPATH": str(PLUGIN), "CUDA_VISIBLE_DEVICES": ""}
    procs = [subprocess.Popen([sys.executable, "-c", WORKER, str(rank), str(live), port], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for rank in range(live)]
    results = []
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=120)
        assert proc.returncode == 0, stderr
        results.append(json.loads(stdout.split("RESULT ")[1]))
    return results


class TestRealGroups(unittest.TestCase):
    def test_one_live_rank(self):
        (r0,) = run_world(1)
        self.assertEqual((r0["world_inside"], r0["world_after"]), (8, 1))
        self.assertEqual(r0["groups"]["0-1-2-3-4-5-6-7"], [8, 0, 1])  # width 8, rank_in_group 0, one process underneath
        self.assertEqual(r0["groups"]["0"], [1, 0, 1])
        self.assertEqual(set(r0["groups"]), {"0-1-2-3-4-5-6-7", "0"})  # singleton groups of dead ranks are skipped
        self.assertEqual(r0["gather_slots"], [1.0] * 8)
        self.assertEqual(r0["scatter"], [0.0, 1.0, 2.0, 3.0])  # chunk 0 of arange(32)
        self.assertEqual(r0["objects"], ["r0"] * 8)
        self.assertEqual(r0["broadcast"], 7)

    def test_two_live_ranks(self):
        r0, r1 = run_world(2)
        for rank, res in enumerate((r0, r1)):
            self.assertEqual(res["groups"]["0-1-2-3-4-5-6-7"], [8, rank, 2])
            self.assertEqual(res["world_inside"], 8)
            self.assertEqual(res["gather_slots"], [1.0, 2.0] + [float(rank + 1)] * 6)
            self.assertEqual(res["objects"], ["r0", "r1"] + [f"r{rank}"] * 6)
            self.assertEqual(res["broadcast"], 7)
        base = [float(v) for v in range(32)]
        # rank r receives the sum over both live ranks of chunk r: (base + 0) + (base + 100)
        self.assertEqual(r0["scatter"], [base[i] * 2 + 100 for i in range(4)])
        self.assertEqual(r1["scatter"], [base[i] * 2 + 100 for i in range(4, 8)])


if __name__ == "__main__":
    unittest.main()
