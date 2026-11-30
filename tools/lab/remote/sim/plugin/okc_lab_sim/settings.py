"""The plugin's configuration, read from the OKC_LAB_SIM environment variable (JSON). Standard library only."""

import json
import os
import re
from dataclasses import dataclass

ENV = "OKC_LAB_SIM"
MIN_LAYERS = 4  # DFLASH: build_target_layer_ids needs at least 4 target layers (dflash_utils.py:374)
# Target text layers only. The draft checkpoint names its layers `layers.<k>.` or `model.layers.<k>.`, never these.
_TARGET_LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.")


@dataclass(frozen=True)
class Settings:
    live: int  # ranks that exist: 0..live-1
    tp: int  # sharding width, as on the judge
    layers: int | None  # keep the first N target layers; None = all
    weights: str  # "dummy" or "real"

    def __post_init__(self):
        if self.live not in (1, 2) or self.tp != 8:
            raise ValueError(f"{ENV}: live must be 1 or 2 and tp must be 8, got live={self.live} tp={self.tp}")
        if self.layers is not None and self.layers < MIN_LAYERS:
            raise ValueError(f"{ENV}: layers must be >= {MIN_LAYERS} (DFLASH), got {self.layers}")
        if self.weights not in ("dummy", "real"):
            raise ValueError(f"{ENV}: weights must be dummy or real, got {self.weights!r}")


def parse(text):
    raw = json.loads(text)
    unknown = set(raw) - {"live", "tp", "layers", "weights"}
    if unknown:
        raise ValueError(f"{ENV}: unknown key(s) {sorted(unknown)}")
    return Settings(live=raw["live"], tp=raw["tp"], layers=raw.get("layers"), weights=raw["weights"])


def from_env(environ=os.environ):
    text = environ.get(ENV)
    return parse(text) if text else None


def drops_tensor(name, layers):
    """True for a checkpoint tensor of a target text layer >= `layers` (never read when truncating)."""
    if layers is None:
        return False
    match = _TARGET_LAYER.match(name)
    return bool(match) and int(match.group(1)) >= layers
