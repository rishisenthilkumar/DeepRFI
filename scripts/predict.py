#!/usr/bin/env python
"""Flag RFI bin by bin, one sub-int at a time, any number of channels and bins.

  python scripts/predict.py weights/deeprfi.pt obs.npz --out flags/      # data (nsub,npol,nchan,nbin), (nsub,nchan,nbin) or (nchan,nbin)
  python scripts/predict.py weights/deeprfi.pt obs.ar  --out flags/      # needs the psrchive python module

Data should be dedispersed, total intensity, with the baseline NOT removed (a removed baseline
hides always-on carriers). Output <name>.flags.npz: flag (nsub,nchan,nbin) bool, prob float16,
freqs. <name>.png shows the first sub-int (or --show N) and its flags.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deeprfi import prep  # noqa: E402
from deeprfi.model import load, predict  # noqa: E402


def read(path):
    """-> data (nsub, nchan, nbin), valid (nsub, nchan), freqs (nchan)"""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            d = f["data"].astype(np.float32)
            w = f["weights"] if "weights" in f.files else None
            fr = np.asarray(f["freqs"], float).reshape(-1)[-d.shape[-2]:] if "freqs" in f.files else np.arange(d.shape[-2], dtype=float)
        d = d[:, 0] if d.ndim == 4 else d[None] if d.ndim == 2 else d
        w = np.ones(d.shape[:2]) if w is None else np.asarray(w).reshape(d.shape[:2])
        return d, w > 0, fr
    import psrchive   # noqa: PLC0415
    ar = psrchive.Archive_load(str(path))
    ar.dedisperse()
    ar.pscrunch()
    fr = np.array([ar.get_Profile(0, 0, c).get_centre_frequency() for c in range(ar.get_nchan())])
    return ar.get_data()[:, 0].astype(np.float32), ar.get_weights() > 0, fr


def plot(png, y, flag, ok, fr, title):
    import matplotlib   # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt   # noqa: PLC0415
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, layout="constrained")
    kw = dict(aspect="auto", origin="lower", interpolation="nearest", extent=[0, 1, fr[0], fr[-1]])
    ax[0].imshow(y, vmin=-3, vmax=8, cmap="viridis", **kw)
    ax[1].imshow(np.where(ok[:, None], flag, 0.35), vmin=0, vmax=1, cmap="Reds", **kw)
    ax[2].imshow(np.where(flag | ~ok[:, None], np.nan, y), vmin=-3, vmax=8, cmap="viridis", **kw)
    for a, t in zip(ax, (title, "flagged bins", "after removing flagged bins")):
        a.set_title(t); a.set_xlabel("phase (turns)")
    ax[0].set_ylabel("frequency")
    fig.savefig(png, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="flags")
    ap.add_argument("--threshold", type=float, help="default: the one tuned on validation")
    ap.add_argument("--show", type=int, default=0, help="sub-int to plot")
    a = ap.parse_args()
    model, thr = load(a.weights)
    thr = a.threshold if a.threshold is not None else thr
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for fn in a.inputs:
        d, valid, fr = read(fn)
        o = np.argsort(fr)                                 # the model was trained with frequency going up
        back = np.argsort(o)
        prob = np.concatenate([predict(model, prep.model_input(d[i][o], valid[i][o])[None]) for i in range(len(d))])
        flag = (prob > thr) & valid[:, o][:, :, None]
        stem = Path(fn).stem
        np.savez_compressed(out / f"{stem}.flags.npz", flag=flag[:, back], prob=prob[:, back].astype(np.float16), freqs=fr, threshold=thr)
        print(f"{fn}: {len(d)} sub-int(s) of {d.shape[1]} x {d.shape[2]}, {flag.mean():.2%} of bins flagged")
        y, ok = prep.flatten(d[a.show][o], valid[a.show][o])
        plot(out / f"{stem}.png", y, flag[a.show], ok, fr[o], f"{stem}, sub-int {a.show}")


if __name__ == "__main__":
    main()
