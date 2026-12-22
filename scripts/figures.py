#!/usr/bin/env python
"""Figures from results/results.json and results/examples.npz:  python scripts/figures.py results/"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BLUE, ORANGE, AQUA, RED, INK = "#257de0", "#f47230", "#00b894", "#c62f2d", "#333333"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999", "font.size": 10,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "legend.frameon": False})
UN, ST = "U-Net", "SumThreshold, pulse subtracted"


def examples(out):
    z = np.load(out / "examples.npz")
    n = int(z["n"])
    fig, ax = plt.subplots(n, 4, figsize=(16, 3.1 * n), sharey="row", layout="constrained")
    red, ov = ListedColormap(["white", RED, "#8c8c8c"]), ListedColormap(["white", BLUE, ORANGE, AQUA, "#8c8c8c"])
    for j in range(n):
        g = {k: z[f"{k}_{j}"] for k in ("flat", "label", "ok", "flags", "freqs")}
        m = json.loads(str(z[f"meta_{j}"]))
        dead = ~g["ok"]
        y, f = g["label"].astype(int), g["flags"].astype(int)
        d = np.where(y & f, 1, np.where(f > y, 2, np.where(y > f, 3, 0)))
        y[dead], f[dead], d[dead] = 2, 2, 4
        kw = dict(aspect="auto", origin="lower", extent=[0, 1, g["freqs"][0], g["freqs"][-1]], interpolation="nearest")
        ax[j, 0].imshow(g["flat"], vmin=-3, vmax=8, cmap="viridis", **kw)
        ax[j, 1].imshow(y, vmin=0, vmax=2, cmap=red, **kw)
        ax[j, 2].imshow(f, vmin=0, vmax=2, cmap=red, **kw)
        ax[j, 3].imshow(d, vmin=0, vmax=4, cmap=ov, **kw)
        src = m["source"].replace("J0835-4510", "Vela")
        ax[j, 0].set_title(f"{src}, pulse S/N {m['snr']:.0f}: one sub-int")
        c = {}
        for e in m["events"]:
            c.setdefault(e["family"], []).append(f"{e['strength']:.0f}")
        ax[j, 1].set_title("label  (" + ", ".join(f"{k} {'/'.join(v)}σ" for k, v in c.items()) + ")", fontsize=8.5)
        ax[j, 2].set_title("U-Net flags")
        ax[j, 3].set_title("flags compared with label")
        ax[j, 0].set_ylabel("frequency (MHz)")
    for a in ax[-1]:
        a.set_xlabel("phase (turns)")
    fig.legend(handles=[Patch(fc=BLUE, label="correct"), Patch(fc=ORANGE, label="false flag"), Patch(fc=AQUA, label="missed"),
                        Patch(fc="#8c8c8c", label="dead channels")], loc="outside upper right", ncols=4)
    fig.savefig(out / "fig_examples.png", dpi=80)


def curves(out, r):
    S = [3, 5, 10, 20, 50]
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey=True, layout="constrained")
    for i, fam in enumerate(("narrowband", "broadband", "sporadic")):
        for k, met in enumerate(("recall", "precision")):
            a = ax[k, i]
            for nm, c in ((UN, BLUE), (ST, ORANGE)):
                a.plot(S, [r["sets"][f"grid|{fam}|{s}"][nm][met] for s in S], "-o", color=c, lw=2, ms=6, label=nm)
            a.grid(axis="y", color="#e3e3e3", lw=0.6)
            a.set_ylim(0, 1.03)
            if k == 0:
                a.set_title(fam)
    ax[0, 0].set_xscale("log"); ax[0, 0].set_xticks(S, S); ax[0, 0].minorticks_off()
    ax[0, 0].set_ylabel("recall per bin"); ax[1, 0].set_ylabel("precision per bin")
    for a in ax[1]:
        a.set_xlabel("peak RFI strength (σ per bin)")
    ax[1, 0].legend(loc="lower right")
    fig.savefig(out / "fig_strength.png", dpi=100)


def clean(out, r):
    Q = [5, 10, 30, 100, 300, 1000]
    fig, ax = plt.subplots(figsize=(6.6, 3.8), layout="constrained")
    for nm, c in ((UN, BLUE), (ST, ORANGE)):
        ax.plot(Q, [max(100 * r["sets"][f"clean|{q}"][nm]["on_pulse_false_flag_rate"], 1e-3) for q in Q], "-o", color=c, lw=2, label=nm)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(Q, Q); ax.minorticks_off()
    ax.grid(axis="y", color="#e3e3e3", lw=0.6)
    ax.set_xlabel("pulse S/N of the sub-int"); ax.set_ylabel("on-pulse bins wrongly flagged (%)")
    ax.set_title("Sub-ints with a pulse and no RFI (0.001 = none or fewer)"); ax.legend()
    fig.savefig(out / "fig_pulse_safety.png", dpi=100)


if __name__ == "__main__":
    o = Path(sys.argv[1])
    R = json.loads((o / "results.json").read_text())
    examples(o); curves(o, R); clean(o, R)
