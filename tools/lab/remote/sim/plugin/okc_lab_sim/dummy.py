"""Dummy weights that are finite and the same on every launch (torch only).

Stock `initialize_dummy_weights` (model_loader/weight_utils.py:1740) leaves integer parameters alone and fills
every floating parameter, including the 8-bit ones, from U(-1e-3, 1e-3). For this NVFP4 model that gives:
- packed FP4 weights (uint8): never written, so whatever `torch.empty` returned (different on each launch);
- FP8 block scales: |x| < 1e-3 rounds to 0 or 2^-9 in e4m3, so almost every scale is 0 (zero weights);
- `input_scale` and k/v scales: random values around 0, possibly negative, later inverted by post-processing.
`fix_dummy_params` runs after the stock function and repairs exactly these.
"""

import zlib

import torch

# Block scale x global scale = 2^-7: FP4 values (0.5..6) give weights of about 0.004..0.05, a plausible magnitude.
# The block scale is 2.0 (e4m3 byte 0x40) so it lies in the patch's SC6 domain (bytes 0x40..0x7F) and the patch's own
# expert kernels run; the global weight_scale_2 carries the rest (2^-8).
FP8_SCALE = 2.0
GLOBAL_SCALE = 2.0**-8
FP4_SUFFIXES = ("weight", "gate_up_proj", "down_proj")  # packed FP4: linears, and Muse's routed experts (muse_spark_nvfp4_moe.py:100)
NEUTRAL_SUFFIXES = ("input_scale", "k_scale", "v_scale", "q_scale", "weight_scale_2", "weight_scale_inv")


def _seed(name):
    return zlib.crc32(name.encode())


@torch.no_grad()
def fix_dummy_params(model):
    """Returns how many parameters of each kind were rewritten (for the log)."""
    done = {"fp8_scale": 0, "neutral": 0, "fp4_bytes": 0}
    for name, param in model.state_dict().items():
        if param.dtype == torch.float8_e4m3fn and "scale" in name:
            param.fill_(FP8_SCALE)
            done["fp8_scale"] += 1
        elif torch.is_floating_point(param) and name.endswith("weight_scale_2"):
            param.fill_(GLOBAL_SCALE)
            done["neutral"] += 1
        elif torch.is_floating_point(param) and name.endswith(NEUTRAL_SUFFIXES):
            param.fill_(1.0)
            done["neutral"] += 1
        elif param.dtype == torch.uint8 and name.endswith(FP4_SUFFIXES):
            generator = torch.Generator(device=param.device).manual_seed(_seed(name))
            param.copy_(torch.randint(0, 256, param.shape, dtype=torch.uint8, generator=generator, device=param.device))
            done["fp4_bytes"] += 1
    return done
