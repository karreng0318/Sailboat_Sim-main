"""Simple GPU backend selector for optional CuPy acceleration.

Set environment variable `USE_GPU=1` to attempt to use CuPy. Falls back
to NumPy transparently if CuPy is not available or `USE_GPU` is not set.

This module exposes:
- `xp`: array module (cupy or numpy)
- `to_cpu(x)`: convert array to numpy.ndarray
- `to_gpu(x)`: convert array to cupy.ndarray if available (no-op otherwise)
- `HAS_CUPY`: True if cupy is active
"""
from __future__ import annotations
import os
try:
    use_gpu = os.environ.get('USE_GPU', '0') == '1'
except Exception:
    use_gpu = False

HAS_CUPY = False
xp = None

if use_gpu:
    try:
        import cupy as _cp
        xp = _cp
        HAS_CUPY = True
    except Exception:
        # CuPy not available; fall back to numpy
        import numpy as _np
        xp = _np
        HAS_CUPY = False
else:
    import numpy as _np
    xp = _np

def to_cpu(x):
    """Return a NumPy array on the host.

    If CuPy is active, converts with `cupy.asnumpy`, otherwise returns input.
    """
    if HAS_CUPY:
        try:
            return xp.asnumpy(x)
        except Exception:
            return x
    return x

def to_gpu(x):
    """Return a CuPy array when CuPy is active, otherwise returns input.
    """
    if HAS_CUPY:
        try:
            return xp.asarray(x)
        except Exception:
            return x
    return x
