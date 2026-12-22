"""Turn a raw sub-int into the model input. Same code for simulated and real data.

All channels keep ONE noise scale. The Tsys level and the noise level are estimated as smooth
functions of frequency (running medians), never per channel, so a narrowband carrier keeps its
offset and its extra noise and stays visible to the model and in plots.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter


def _smooth(v, valid, w):
    """Running median over frequency; dead channels interpolated; odd reflection at the band
    edges so a sloping bandpass is followed right to the edge."""
    i = np.arange(v.size)
    if valid.sum() < 3:
        return np.full(v.size, np.median(v[valid]) if valid.any() else 0.0)
    v = np.interp(i, i[valid], v[valid])
    h = min(w // 2, v.size - 1)
    lo, hi = np.median(v[:3]), np.median(v[-3:])
    p = np.concatenate([2 * lo - v[h:0:-1], v, 2 * hi - v[-2:-h - 2:-1]])
    return median_filter(p, size=2 * h + 1, mode="nearest")[h:h + v.size]


def flatten(x, valid=None):
    """(nchan, nbin) raw -> flattened sub-int in units of the noise sigma, valid mask."""
    x = np.asarray(x, np.float64)
    med = np.median(x, axis=1)
    d = np.diff(x, axis=1)
    sig = 1.4826 * np.median(np.abs(d - np.median(d, axis=1, keepdims=True)), axis=1) / np.sqrt(2)
    ok = (sig > 0) & np.isfinite(sig) & np.isfinite(med)
    if valid is not None:
        ok &= np.asarray(valid, bool)
    w = max(9, (x.shape[0] // 8) | 1)
    s = _smooth(np.where(ok, sig, 0), ok, w)
    b = _smooth(np.where(ok, med, 0), ok, w)
    s = np.maximum(s, 1e-3 * (np.median(sig[ok]) if ok.any() else 1.0) + 1e-30)
    y = (x - b[:, None]) / s[:, None]
    y[~ok] = 0
    return y.astype(np.float32), ok


def model_input(x, valid=None):
    """(3, nchan, nbin): asinh(flattened), asinh(flattened minus channel median), valid."""
    y, ok = flatten(x, valid)
    z = y - np.median(y, axis=1, keepdims=True)
    v = np.repeat(ok[:, None], y.shape[1], 1).astype(np.float32)
    return np.stack([np.arcsinh(y), np.arcsinh(z), v]).astype(np.float32)
