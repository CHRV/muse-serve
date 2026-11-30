"""Hook table entries and their installation. The registry classes are passed in, so tests can use their own copy.

Two stock behaviours force this wrapper (srt/plugins/__init__.py:99-125, hook_registry.py:140-150):
- an exception in a plugin function is logged and swallowed, and so is a failure to apply a hook;
- hooks are applied after all plugins ran.
So `install` resolves every target itself, applies the hooks itself, checks that each one was applied, and
raises SystemExit (not an Exception, so `load_plugins` lets it through) naming the first target that is missing.
"""

import logging
import pkgutil
from collections.abc import Callable
from typing import NamedTuple

logger = logging.getLogger("okc_lab_sim")


class Hook(NamedTuple):
    target: str  # module:qualname written with dots, as HookRegistry wants it
    kind: str  # before | after | around | replace
    fn: Callable
    relies: tuple  # stock "path:line" strings the hook depends on (relative to sglang/); the first is the target's def


def resolve_all(hooks):
    """Import and look up every target now; the names that do not resolve are returned with their error."""
    missing = []
    for hook in hooks:
        try:
            pkgutil.resolve_name(hook.target)
        except Exception as exc:  # noqa: BLE001  ImportError, AttributeError, ValueError, anything an import can raise
            missing.append(f"{hook.target} ({type(exc).__name__}: {exc})")
    return missing


def install(hooks, registry, hook_type):
    missing = resolve_all(hooks)
    if missing:
        raise SystemExit("okc_lab_sim: hook target(s) not found in this SGLang tree: " + "; ".join(missing))
    for hook in hooks:
        registry.register(hook.target, hook.fn, hook_type[hook.kind.upper()])
        logger.info("okc_lab_sim hook %-7s %s (relies on %s)", hook.kind, hook.target, ", ".join(hook.relies))
    registry.apply_hooks()
    not_applied = [hook.target for hook in hooks if hook.target not in registry._patched]
    if not_applied:
        raise SystemExit("okc_lab_sim: hook(s) not applied (see 'Failed to apply hooks' above): " + ", ".join(not_applied))
