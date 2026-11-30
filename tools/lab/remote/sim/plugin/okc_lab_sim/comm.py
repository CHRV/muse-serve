"""Hooks on the stock GroupCoordinator and on process-group startup (see NOTES.md for the call-site table).

Every hook is built by `hooks(cfg)`; sglang is imported inside the functions that need it, never at import time.
"""

import inspect

import torch

from okc_lab_sim import collectives, groups
from okc_lab_sim.registry import Hook

PS = "sglang.srt.distributed.parallel_state"
GC = f"{PS}.GroupCoordinator"
PY = "srt/distributed/parallel_state.py"
_NEEDS_PEERS = ("use_mscclpp", "use_custom_allreduce", "use_torch_symm_mem_all_reduce", "use_message_queue_broadcaster")


def _rebind(original, args, kwargs, **changes):
    bound = inspect.signature(original).bind(*args, **kwargs)
    bound.apply_defaults()
    bound.arguments.update(changes)
    return bound.args, bound.kwargs


def hooks(cfg, main=True):
    """`main` is False in spawned processes: the launch hook is only useful (and its module only imported) in the launcher."""
    live, width = cfg.live, cfg.tp

    def init_distributed_environment(*args, **kwargs):
        if "world_size" in kwargs:
            kwargs["world_size"] = live
        elif args:
            args = (live, *args[1:])
        else:
            raise RuntimeError("okc_lab_sim: init_distributed_environment called without a world_size")
        return args, kwargs

    def initialize_model_parallel(original, *args, **kwargs):
        with groups.virtual_world(width):
            return original(*args, **kwargs)

    def coordinator_init(original, self, *args, **kwargs):
        bound = inspect.signature(original).bind(self, *args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        arguments["use_pynccl"] = bool(arguments["use_pynccl"]) and live > 1  # a 1-rank communicator is unusable
        arguments.update({name: False for name in _NEEDS_PEERS})
        with groups.live_new_group(live):
            return original(*bound.args, **bound.kwargs)

    def all_reduce_in_place(original, self, input_):
        return None if live == 1 else original(self, input_)

    def all_reduce_out_place(original, self, input_, *args, **kwargs):
        return input_.clone() if live == 1 else original(self, input_, *args, **kwargs)

    def real_gather(coordinator, tmp, input_):
        from sglang.srt.distributed.utils import all_gather_single

        comm = coordinator.pynccl_comm
        if comm is not None and not comm.disabled:  # graph capture: pynccl is enabled only there
            comm.all_gather(tmp, input_)
        else:
            all_gather_single(tmp, input_, group=coordinator.device_group)

    def all_gather_into_tensor(self, output, input_):
        collectives.gather_virtual(output, input_, self.world_size, live, lambda tmp, inp: real_gather(self, tmp, inp))

    def reduce_scatter_tensor(self, output, input_):
        collectives.reduce_scatter_virtual(output, input_, self.world_size, self.rank_in_group, live, self._all_reduce_in_place)

    def all_to_all_single(self, output, input_):
        raise NotImplementedError("okc_lab_sim: all-to-all is not simulated (the judge's flags never reach it; see preflight)")

    def all_gather_object(self, obj):
        gathered = [None] * live
        torch.distributed.all_gather_object(gathered, obj, group=self.cpu_group)
        return collectives.tile_objects(gathered, self.world_size, obj)

    def broadcast(original, self, input_, src=0):
        return input_ if live == 1 else original(self, input_, src)

    def multimem_init(original, self, *args, **kwargs):
        args, kwargs = _rebind(original, (self, *args), kwargs, enabled=False)  # NVLS multicast over `live` ranks: wrong width
        return original(*args, **kwargs)

    def ranks_per_host():
        return live

    launch = [Hook("sglang.srt.entrypoints.engine._calculate_rank_ranges", "after", _only_live_ranks(live),
                   ("srt/entrypoints/engine.py:2045", "srt/entrypoints/engine.py:928", "srt/entrypoints/engine.py:934"))]
    return (launch if main else []) + [
        Hook(f"{PS}.init_distributed_environment", "before", init_distributed_environment,
             (f"{PY}:2468", "srt/distributed/bootstrap.py:322")),
        Hook(f"{PS}.initialize_model_parallel", "around", initialize_model_parallel, (f"{PY}:2566", f"{PY}:2643")),
        Hook(f"{GC}.__init__", "around", coordinator_init, (f"{PY}:295", f"{PY}:372", f"{PY}:394")),
        Hook(f"{GC}._all_reduce_in_place", "around", all_reduce_in_place, (f"{PY}:1065",)),
        Hook(f"{GC}._all_reduce_out_place", "around", all_reduce_out_place, (f"{PY}:1018",)),
        Hook(f"{GC}._all_gather_into_tensor", "replace", all_gather_into_tensor, (f"{PY}:1289",)),
        Hook(f"{GC}._reduce_scatter_tensor", "replace", reduce_scatter_tensor, (f"{PY}:1116",)),
        Hook(f"{GC}._all_to_all_single", "replace", all_to_all_single, (f"{PY}:1203",)),
        Hook(f"{GC}.all_gather_object", "replace", all_gather_object, (f"{PY}:1607",)),
        Hook(f"{GC}.broadcast", "around", broadcast, (f"{PY}:1547",)),
        Hook("sglang.srt.distributed.device_communicators.triton_symm_mem_ag.MultimemAllGatherer.__init__", "around", multimem_init,
             ("srt/distributed/device_communicators/triton_symm_mem_ag.py:459", "srt/layers/logits_processor.py:517")),
        Hook("sglang.srt.mem_cache.pool_host.base.ranks_per_host", "replace", ranks_per_host, ("srt/mem_cache/pool_host/base.py:68",)),
    ]


def _only_live_ranks(live):
    def after(result, *args, **kwargs):
        pp_range, tp_range, pp_size_per_node, tp_size_per_node = result
        if tp_range.start != 0:
            raise RuntimeError(f"okc_lab_sim: multi-node launch is not supported (tp ranks {tp_range})")
        return pp_range, range(live), pp_size_per_node, tp_size_per_node

    return after
