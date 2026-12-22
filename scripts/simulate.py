#!/usr/bin/env python
"""Make one sub-int with a chosen pulse S/N and chosen RFI sources, plus its exact per-bin label.

  python scripts/simulate.py demo.npz --snr 100 --narrowband 2 --broadband 1 --sporadic 2 --strength 10
  python scripts/simulate.py demo.npz --pulsar J0740+6620 --snr 50 --nchan 512 --nbin 512 --seed 3

Writes data (nchan,nbin), rfi (injected, sigma per bin), label (rfi >= 1), kind (1 narrowband,
2 broadband, 3 sporadic), weights, freqs, meta, and a plot next to it. Without --strength each source gets its
own peak strength between 3 and 50 sigma.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deeprfi import prep, sim  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--snr", type=float, default=100)
    for f in sim.KIND_ID:
        ap.add_argument(f"--{f}", type=int, default=0, help="number of sources")
    ap.add_argument("--strength", type=float)
    ap.add_argument("--pulsar", default=None, help="synthetic, or one of: " + ", ".join(sorted(sim.load_templates())))
    ap.add_argument("--nchan", type=int, default=256)
    ap.add_argument("--nbin", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    fam = [f for f in sim.KIND_ID for _ in range(getattr(a, f))]
    s = sim.make_subint(np.random.default_rng(a.seed), sim.load_templates(), a.nchan, a.nbin, snr=a.snr, families=fam,
                        strength=a.strength, pool=[a.pulsar] if a.pulsar else None)
    np.savez_compressed(a.out, data=s["data"], rfi=s["rfi"], label=s["label"], kind=s["kind"], freqs=s["freqs"],
                        weights=s["valid"][None].astype(np.float32), meta=json.dumps(s["meta"]))
    y, _ = prep.flatten(s["data"], s["valid"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    kw = dict(aspect="auto", origin="lower", interpolation="nearest", extent=[0, 1, s["freqs"][0], s["freqs"][-1]])
    ax[0].imshow(y, vmin=-3, vmax=8, cmap="viridis", **kw)
    ax[0].set_title(f"{s['meta']['source']}, pulse S/N {a.snr:g}, with RFI")
    ax[1].imshow(s["label"], vmin=0, vmax=1, cmap="Reds", **kw)
    ax[1].set_title("RFI label (injected RFI of 1 sigma or more)")
    ax[0].set_ylabel("frequency (MHz)")
    for x in ax:
        x.set_xlabel("phase (turns)")
    fig.savefig(Path(a.out).with_suffix(".png"), dpi=100)
    print(f"{len(fam)} RFI source(s), {s['label'].mean():.2%} of bins labelled RFI")


if __name__ == "__main__":
    main()
