"""
Mixed precision helpers.

╭ POLICY ──────────────────────────────────────────────────────────────────────╮
│ "auto" picks bfloat16 mixed precision only where bf16 is native:             │
│   • CUDA, compute capability >= 8.0 (Ampere, Ada, Hopper, ...) → bf16-mixed  │
│   • everything else → 32-true (float32):                                     │
│       - MPS / CPU: bf16 autocast is missing or slower than fp32              │
│       - CUDA < 8.0 (e.g. RTX 20xx, capability 7.5): bf16 is only EMULATED.   │
│         Measured on an RTX 2070 SUPER: fp32 7.0, bf16 4.8, fp16 30.7 TFLOP/s │
│         On those GPUs "16-mixed" (fp16 + loss scaling) is the precision that │
│         uses the tensor cores; it can be selected explicitly in the config.  │
╰──────────────────────────────────────────────────────────────────────────────╯

Even inside an autocast region some operations are kept in float32 on purpose, as in
the MDLM reference implementation (kuleshov-group/mdlm: models/dit.py and
models/autoregressive.py disable autocast around them):
    • layer norms                          (models/base_model.py, LayerNorm)
    • rotary position embeddings           (models/base_model.py, attention)
    • the diffusion-time embedding         (models/DiT.py, TimestepEmbedder)
    • log-softmax / SUBS parameterization  (diffusion_lightning.py, Diffusion.forward)
The matmuls (QKV, attention, FFN, adaLN, output projection) run in the low precision dtype.
The residual stream stays in float32: embeddings are fp32 and every residual addition
promotes back to fp32.
"""
import contextlib

import torch


SUPPORTED_PRECISIONS = ("auto", "bf16-mixed", "16-mixed", "32-true")

_AUTOCAST_DTYPES = {"bf16-mixed": torch.bfloat16,
                    "16-mixed":   torch.float16}


def bf16_natively_supported(device: str) -> bool:
    """True only when bf16 runs on dedicated hardware (no emulation)."""
    if device != "cuda" or not torch.cuda.is_available():
        return False
    return torch.cuda.is_bf16_supported(including_emulation=False)


def resolve_precision(device: str, requested: str | None = "auto") -> str:
    """Return the Lightning precision string to use on `device`."""
    requested = requested or "auto"
    if requested not in SUPPORTED_PRECISIONS:
        raise ValueError(f"precision must be one of {SUPPORTED_PRECISIONS}, "
                         f"got '{requested}'")
    if requested != "auto":
        if requested in _AUTOCAST_DTYPES and device not in ("cuda", "cpu"):
            print(f"[precision] '{requested}' not supported on {device}, "
                  f"falling back to 32-true")
            return "32-true"
        return requested
    return "bf16-mixed" if bf16_natively_supported(device) else "32-true"


def autocast(device_type: str, precision: str):
    """Autocast context for a Lightning precision string (no-op for full precision)."""
    dtype = _AUTOCAST_DTYPES.get(precision)
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device_type, dtype=dtype)


def fp32_region(device_type: str):
    """Disable autocast: the enclosed (precision-critical) ops run in float32."""
    try:
        return torch.autocast(device_type=device_type, enabled=False)
    except RuntimeError:                                                        # device without autocast support:
        return contextlib.nullcontext()                                         # nothing to disable
