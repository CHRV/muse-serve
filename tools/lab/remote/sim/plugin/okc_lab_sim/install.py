"""What `load()` runs when OKC_LAB_SIM is set: parse, build the hook table, resolve and apply every hook."""

import logging
import multiprocessing
import os
import sys

from okc_lab_sim import comm, model, registry, settings

logger = logging.getLogger("okc_lab_sim")


def hook_table(cfg):
    return comm.hooks(cfg, main=multiprocessing.parent_process() is None) + model.hooks(cfg)


def install_from_env():
    if not logging.getLogger().handlers:  # the plugin loads before sglang configures logging
        logging.basicConfig(level=logging.INFO, format="[%(asctime)s okc_lab_sim] %(message)s")
    try:
        cfg = settings.from_env()
        logger.info("okc_lab_sim: pid %s, settings %s", os.getpid(), cfg)
        # The logger line can be dropped (the plugin loads before sglang configures logging); the server's readiness
        # check looks for this marker, so it also goes straight to stderr, which the server log always captures.
        print(f"okc_lab_sim: pid {os.getpid()}, plugin loaded", file=sys.stderr, flush=True)
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        registry.install(hook_table(cfg), HookRegistry, HookType)
    except SystemExit:
        raise
    except BaseException as exc:  # load_plugins would log and swallow an Exception: a run on a paid GPU must not go on
        logger.exception("okc_lab_sim: plugin failed")
        print(f"okc_lab_sim: plugin failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc
