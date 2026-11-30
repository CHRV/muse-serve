"""Collectives at a virtual width. Uses torch only, so it runs on CPU in tests.

A group of `width` (8) ranks of which only `live` (1 or 2) exist. The shapes are those of the full group; the
data of the missing ranks is replaced by the local rank's data, so the result is not the model's, but it has
the right shape and every live rank computes from the same inputs. The real communication, if any, is done
by a callable given by the caller (pynccl inside a CUDA graph, torch.distributed otherwise).
"""

import torch


def gather_virtual(output, input, width, live, real_gather):
    """All-gather into `output` (rank-major, `width` chunks): live ranks' data in their slots, local data elsewhere.

    `real_gather(tmp, input)` is a real all-gather over the live ranks into `tmp` (`live` chunks); unused when live == 1.
    """
    n = input.numel()
    out = output.view(width, n)
    if live == 1:
        out.copy_(input.reshape(1, n).expand(width, n))
        return
    input = input.contiguous()
    shape = (live * input.shape[0], *input.shape[1:]) if input.dim() else (live,)  # the shape torch's all-gather expects
    tmp = torch.empty(shape, dtype=input.dtype, device=input.device)
    real_gather(tmp, input)
    out[:live].copy_(tmp.view(live, n))
    out[live:].copy_(input.view(1, n).expand(width - live, n))


def reduce_scatter_virtual(output, input, width, rank, live, real_all_reduce):
    """Reduce-scatter: this rank's chunk of the sum over the live ranks (the chunk itself when live == 1).

    `real_all_reduce(t)` reduces `t` in place over the live ranks; unused when live == 1.
    """
    n = output.numel()
    if input.numel() != width * n:
        raise ValueError(f"reduce_scatter: input has {input.numel()} elements, expected {width} x {n}")
    if live > 1:
        input = input.clone()
        real_all_reduce(input)
    output.copy_(input.reshape(width, n)[rank].view_as(output))


def tile_objects(gathered, width, local):
    """Object all-gather result of the live ranks, padded to `width` with the local object."""
    return list(gathered) + [local] * (width - len(gathered))
