"""One folded sub-integration (frequency x phase) with known RFI and a per-bin label.

    s = make_subint(rng, templates, nchan=256, nbin=256, snr=100, families=["narrowband", "broadband"])
    s["data"]   (nchan, nbin)  Stokes I: (pulse + noise + RFI + Tsys) x bandpass, dropped channels = 0
    s["rfi"]    (nchan, nbin)  injected RFI alone, in units of the noise sigma of one bin
    s["label"]  (nchan, nbin)  1 where rfi >= LABEL_SIGMA, else 0. No channel rules, no ignored bins.
    s["kind"]   (nchan, nbin)  0 none, 1 narrowband, 2 broadband, 3 sporadic (strongest source in the bin)

The RFI comes from rfinject, used with a single sub-int: `make_source` only picks the emitters.
RFI is not dispersed, so in these dedispersed data a broadband impulse is a curved track.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from rfinject import instrument as INS
from rfinject import rfi as R

TPL_DIR = Path(__file__).resolve().parent / "templates"
LABEL_SIGMA = 1.0                     # a bin is RFI when the injected RFI reaches this many sigma
STRENGTH = (3.0, 50.0)                # peak strength of every source, sigma per bin (log-uniform)
KINDS = {1: "narrowband", 2: "broadband", 3: "sporadic"}
KIND_ID = {v: k for k, v in KINDS.items()}
LN2 = np.log(2.0)

# period (s), DM (pc cm^-3), approximate catalogue values
CAT = {"J0534+2200": (0.0333924, 56.77), "J0358+5413": (0.156384, 57.14), "J0332+5434": (0.714520, 26.76),
       "J0835-4510": (0.089328, 67.97), "J0437-4715": (0.0057575, 2.64), "J1713+0747": (0.0045702, 15.92),
       "J1022+1001": (0.0164529, 10.25), "J1012+5307": (0.0052558, 9.02), "J0613-0200": (0.0030619, 38.78),
       "J2145-0750": (0.0160524, 9.00), "J0740+6620": (0.0028858, 14.96)}
HELDOUT_PSRS = ["J0740+6620", "J0835-4510"]
TRAIN_PSRS = [p for p in CAT if p not in HELDOUT_PSRS]


def lu(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


# ----------------------------------------------------------------------------- pulse
def vonmises(ph, mu, fwhm):
    """ph (..., n), mu / fwhm broadcastable -> peak-normalised circular bump."""
    fwhm = np.clip(fwhm, 1e-4, 0.9)
    k = LN2 / (1.0 - np.cos(np.pi * fwhm))
    return np.exp(k * (np.cos(2 * np.pi * (ph - mu)) - 1.0))


def _resample(y, n):
    Y = np.fft.rfft(y)
    out = np.zeros(n // 2 + 1, complex)
    k = min(len(Y), len(out))
    out[:k] = Y[:k] * (n / len(y))
    return np.fft.irfft(out, n)


def load_templates():
    T = {p: ("model", json.loads((TPL_DIR / f"{p}.json").read_text())) for p in ("J0534+2200", "J0358+5413")}
    for p, lst in json.loads((TPL_DIR / "epn_inpta_templates.json").read_text()).items():
        T[p] = ("pair", [(d["freq"], np.asarray(d["I"])) for d in lst])
    return T


def template_portrait(tpl, freqs, nbin, os=4):
    kind, t = tpl
    if kind == "model":
        ph = ((np.arange(nbin * os) + 0.5) / (nbin * os))[None]
        x = np.log(np.clip(freqs, *t["f_fit_range"]) / t["f_ref"])[:, None]
        p = 0
        for c in t["components"]:
            p = p + np.exp(np.polyval(c["amp"][::-1], x)) * vonmises(
                ph, np.polyval(c["loc"][::-1], x), np.exp(np.polyval(c["width"][::-1], x)))
        p = p.reshape(freqs.size, nbin, os).mean(-1)
    else:
        (f0, y0), (f1, y1) = t
        w = np.clip(np.log(freqs / f0) / np.log(f1 / f0), 0, 1)[:, None]
        p = np.clip((1 - w) * _resample(y0, nbin) + w * _resample(y1, nbin), 0, None)
    return p / p.max()


def synthetic_portrait(freqs, fc, nbin, rng, os=4):
    """1-3 components + optional interpulse, widths and separations evolving with frequency."""
    ph = ((np.arange(nbin * os) + 0.5) / (nbin * os))[None]
    r = (freqs / fc)[:, None]
    duty, n = lu(rng, 0.005, 0.4), int(rng.integers(1, 4))
    comps = [(rng.normal(0, duty / 3) if k else 0.0, duty * rng.uniform(0.2, 0.7) if n > 1 else duty,
              rng.uniform(0.2, 1.0) if k else 1.0, rng.normal(0, 0.8)) for k in range(n)]
    wi, si = rng.uniform(-0.4, 0.1), rng.uniform(-0.4, 0.0)
    p = 0
    for mu, w, a, ai in comps:
        p = p + a * r ** ai * vonmises(ph, mu * r ** si, w * r ** wi)
    if rng.random() < 0.15:
        p = p + rng.uniform(0.05, 0.6) * vonmises(ph, 0.5, duty * rng.uniform(0.3, 1.0))
    p = p.reshape(freqs.size, nbin, os).mean(-1)
    return p / p.max()


def _fourier(port, H):
    return np.fft.irfft(np.fft.rfft(port, axis=1) * H, port.shape[1], axis=1)


def make_pulse(rng, tpl, freqs, fc, nbin, snr):
    """Noise-free pulse portrait in sigma units. snr: S/N of the band-integrated sub-int profile."""
    nchan = freqs.size
    p = synthetic_portrait(freqs, fc, nbin, rng) if tpl is None else template_portrait(tpl, freqs, nbin)
    p = p * (freqs / fc)[:, None] ** rng.uniform(-3, 0)
    k = np.arange(nbin // 2 + 1)[None]
    if rng.random() < 0.4:                                               # scattering ~ f^-4.4
        p = _fourier(p, 1 / (1 + 2j * np.pi * k * (lu(rng, 1e-4, 0.05) * (freqs / fc) ** -4.4)[:, None]))
    p = _fourier(p, np.exp(-2j * np.pi * k * rng.uniform(0, 1)))         # random phase
    if rng.random() < 0.6:                                               # scintillation across the band
        m = int(np.clip(lu(rng, 1, 60), 1, nchan // 2)) + 3
        z = rng.standard_normal(m) + 1j * rng.standard_normal(m)
        x = np.linspace(0, m - 1, nchan)
        g = np.interp(x, np.arange(m), z.real) ** 2 + np.interp(x, np.arange(m), z.imag) ** 2
        p = p * (g / g.mean())[:, None]
    prof = p.sum(0)
    weq = prof.sum() / prof.max()
    return p * snr * np.sqrt(nchan * weq) / prof.sum(), prof > 0.05 * prof.max()


# ----------------------------------------------------------------------------- RFI sources
def make_source(rng, family, freqs, P, nbin, strength=None):
    """One rfinject event of the given family. Peak strength in sigma per bin."""
    df = abs(freqs[1] - freqs[0])
    fmin, fmax = freqs.min() - df / 2, freqs.max() + df / 2
    S = lu(rng, *STRENGTH) if strength is None else float(strength)
    if family == "broadband":
        span = fmax - fmin
        lo, hi = fmin, fmax
        if rng.random() < 0.4:                                           # only part of the band
            w = rng.uniform(0.3, 0.8) * span
            lo = rng.uniform(fmin, fmax - w)
            hi = lo + w
        width = lu(rng, 1.5, 0.04 * nbin) / nbin * P
        if rng.random() < 0.75:
            return dict(kind="impulsive", f_lo=lo, f_hi=hi, width_s=width, strength=S)
        return dict(kind="periodic", f_lo=lo, f_hi=hi, width_s=width, strength=S, duty=1.0,
                    period_s=P / int(rng.integers(2, 5)))
    nch = int(round(lu(rng, 1, 10)))                                     # 1-10 channels wide
    c0 = int(rng.integers(0, freqs.size - nch + 1))
    f = np.sort(freqs)[c0:c0 + nch]
    ev = dict(f_lo=f[0] - 0.499 * df, f_hi=f[-1] + 0.499 * df, strength=S, duty=1.0)
    if family == "narrowband":
        r = rng.random()
        if r < 0.45:                                                     # always on
            return dict(ev, kind="cw", fluct=[0.02, 0.2])
        if r < 0.75:                                                     # pulsed (radar, TDMA)
            k = int(rng.integers(2, 9))
            return dict(ev, kind="periodic", period_s=P / k, width_s=rng.uniform(0.1, 0.6) * P / k)
        return dict(ev, kind="bursty", shapes=["step"])                  # on for part of the phase
    return dict(ev, kind="bursty", shapes=[str(rng.choice(["bump", "spikes"]))])   # sporadic


def render(ev, freqs, P, DM, fc, nbin, rng):
    """Render one event with rfinject for one sub-int -> (nchan, nbin) in sigma units."""
    z = np.zeros((1, 1, freqs.size, nbin), np.float32)
    t_sub = 10.0
    out, _ = R.apply(z, freqs, float(freqs[1] - freqs[0]), np.array([t_sub / 2]), t_sub, P, DM, fc, 1.0,
                     {"events": [dict(ev)]}, rng, dedispersed=True)
    return out[0, 0]


def make_subint(rng, templates, nchan=256, nbin=256, snr=None, families=None, strength=None, pool=None,
                instrument=True):
    """snr: pulse S/N (None = log-uniform 5-1000, 0 = no pulse). families: list of RFI families to
    inject (None = 0-6 random ones, [] = none). strength: fixed peak strength for all sources."""
    if rng.random() < 0.6:                                               # EDD-like L band
        fc, bw = rng.uniform(1300, 1500), rng.uniform(200, 500)
    else:
        fc = lu(rng, 500, 3000)
        bw = fc * rng.uniform(0.1, 0.5)
    freqs = fc + (np.arange(nchan) + 0.5 - nchan / 2) * bw / nchan
    pool = (["synthetic"] * len(TRAIN_PSRS) + TRAIN_PSRS) if pool is None else pool
    src = str(rng.choice(pool))
    P, DM = (lu(rng, 1.5e-3, 2.0), lu(rng, 3, 100)) if src == "synthetic" else CAT[src]
    if snr is None:
        snr = lu(rng, 5, 1000) if rng.random() < 0.95 else 0.0
    x = rng.standard_normal((nchan, nbin))
    on = np.zeros(nbin, bool)
    if snr > 0:
        pulse, on = make_pulse(rng, None if src == "synthetic" else templates[src], freqs, fc, nbin, snr)
        x += pulse
    if families is None:
        n = 0 if rng.random() < 0.12 else int(rng.integers(1, 7))
        families = [str(f) for f in rng.choice(list(KIND_ID), size=n, p=[0.4, 0.25, 0.35])]
    rfi = np.zeros((nchan, nbin), np.float32)
    best = np.zeros((nchan, nbin), np.float32)
    kind = np.zeros((nchan, nbin), np.uint8)
    events = []
    for fam in families:
        ev = make_source(rng, fam, freqs, P, nbin, strength)
        r = render(ev, freqs, P, DM, fc, nbin, rng)
        rfi += r
        kind[(r > best) & (r > 0)] = KIND_ID[fam]
        best = np.maximum(best, r)
        events.append({k: v for k, v in dict(ev, family=fam).items() if k not in ("fluct",)})
    x = x + rfi
    valid, gain = np.ones(nchan, bool), np.ones(nchan)
    if instrument:                                                       # Tsys level, bandpass, dead channels
        x += rng.uniform(0, 50)
        cfg = dict(bandpass=True, edge_frac=rng.uniform(0, 0.08), edge_floor=0.2, slope_db=rng.uniform(-2, 2),
                   ripple_frac=rng.uniform(0, 0.02), ripple_mhz=rng.uniform(0.1, 0.5) * bw)
        if rng.random() < 0.3:
            cfg.update(drop_blocks=1, drop_block_chans=int(rng.integers(2, max(3, nchan // 16))))
        y, info = INS.apply(x[None, None].astype(np.float32), freqs, np.array([5.0]), cfg, rng, np.ones(nchan), 0.0)
        x, valid, gain = y[0, 0], ~info["dropped"][0], info["bandpass"][0]
    label = (rfi >= LABEL_SIGMA) & valid[:, None]
    return dict(data=x.astype(np.float32), rfi=rfi, label=label, kind=np.where(label, kind, 0).astype(np.uint8),
                valid=valid, gain=np.asarray(gain, np.float32), onpulse=on, freqs=freqs.astype(np.float32),
                meta=dict(source=src, P=P, DM=DM, snr=float(snr), fc=float(fc), bw=float(bw), events=events))
