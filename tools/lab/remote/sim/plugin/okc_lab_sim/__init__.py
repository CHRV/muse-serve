"""SGLang plugin: serve rank r of TP8/EP8 on the 1 or 2 GPUs that exist (see sim/NOTES.md).

Discovered through the entry-point group `sglang.srt.plugins` (the dist-info next to this package). The entry
function `load()` takes no argument. It does nothing when OKC_LAB_SIM is absent and imports nothing heavy.
"""

import os

ENV = "OKC_LAB_SIM"


def load():
    if not os.environ.get(ENV):
        return
    from okc_lab_sim.install import install_from_env

    install_from_env()
