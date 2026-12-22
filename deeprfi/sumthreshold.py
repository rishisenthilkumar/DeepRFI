"""SumThreshold (Offringa et al. 2010), the standard non-ML per-bin flagger (as in AOFlagger).

A run of M neighbouring bins along phase or frequency is flagged when its mean exceeds
chi1 / rho^log2(M). Bins already flagged by shorter runs count as chi_M, so one bright bin does
not drag its neighbours in. The pulse is a problem for it, so `remove_pulse` can first subtract
the band-averaged profile, scaled per channel by least squares.
"""
from __future__ import annotations

import numpy as np


def _runs(a, flag, M, chi):
    """Along the last axis; a is already extended circularly if needed."""
    v = np.where(flag, np.minimum(a, chi), a)
    c = np.cumsum(np.pad(v, ((0, 0), (1, 0))), axis=1)
    hit = (c[:, M:] - c[:, :-M]) > chi * M                 # window starting at i
    k = np.cumsum(np.pad(hit.astype(np.int32), ((0, 0), (M, M - 1))), axis=1)
    return flag | ((k[:, M:][:, :a.shape[1]] - k[:, :a.shape[1]]) > 0)


def sumthreshold(y, chi1=6.0, rho=1.5, max_run=64):
    flag = np.zeros(y.shape, bool)
    M = 1
    while M <= max_run:
        chi = chi1 / rho ** np.log2(M)
        w = min(M, y.shape[1])
        yy, ff = np.concatenate([y, y[:, :w]], 1), np.concatenate([flag, flag[:, :w]], 1)
        f = _runs(yy, ff, w, chi)                          # along phase (wraps)
        fp = f[:, :y.shape[1]].copy()
        fp[:, :w] |= f[:, y.shape[1]:]
        ft = _runs(y.T, flag.T, min(M, y.shape[0]), chi).T  # along frequency
        flag = fp | ft
        M *= 2
    return flag


def remove_pulse(y, ok):
    """Subtract the median profile over channels, scaled per channel."""
    z = y - np.median(y, axis=1, keepdims=True)
    p = np.median(z[ok], axis=0) if ok.any() else np.zeros(y.shape[1])
    p = p - np.median(p)
    if (p ** 2).sum() <= 0:
        return y
    top = p > 0.3 * p.max()
    a = np.median(z[:, top] / p[top], axis=1)              # robust per-channel scale
    return y - a[:, None] * p[None]
