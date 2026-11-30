"""Process-group construction for a rank subset. Uses torch only (no sglang import), so it runs on CPU in tests.

The world holds `live` processes, but every model-parallel group must keep its full width and the real
`rank_in_group`. Two context managers do that while the stock GroupCoordinator code runs unchanged:
`virtual_world` makes the stock "world size must equal tp*pp" check see the full width, and `live_new_group`
drops the ranks that do not exist from every `new_group` call.
"""

from contextlib import contextmanager

import torch.distributed as dist


def live_ranks(ranks, live):
    """The members of a rank list that exist (ranks 0..live-1), in order."""
    return [r for r in ranks if r < live]


@contextmanager
def virtual_world(width):
    """`torch.distributed.get_world_size()` without a group returns `width`; with a group it is unchanged."""
    real = dist.get_world_size

    def get_world_size(group=None):
        return width if group is None else real(group)

    dist.get_world_size = get_world_size
    try:
        yield
    finally:
        dist.get_world_size = real


@contextmanager
def live_new_group(live):
    """`new_group(ranks, ...)` is called with the live members only. A list with no live member is skipped.

    Every process runs the same sequence of calls and takes the same decision for each, which `new_group`
    requires (all processes of the world call it, members or not).
    """
    real = dist.new_group

    def new_group(ranks=None, *args, **kwargs):
        if ranks is None:
            return real(ranks, *args, **kwargs)
        kept = live_ranks(list(ranks), live)
        return real(kept, *args, **kwargs) if kept else None

    dist.new_group = new_group
    try:
        yield
    finally:
        dist.new_group = real
