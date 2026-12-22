#!/usr/bin/env python
"""Is it really per bin? Scores only the channels where RFI covers part of the turn.

  python scripts/partial_channels.py weights/deeprfi.pt results/

Uses the first 600 sub-ints of the main test set in evaluate.py.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import Count, load, make, predict  # noqa: E402

if __name__ == "__main__":
    model, thr = load(sys.argv[1])
    with ProcessPoolExecutor(4) as ex:
        S = list(ex.map(make, [(900_000_200 + i, {}) for i in range(600)], chunksize=16))
    P = predict(model, np.stack([s["x"] for s in S])) > thr
    part, full = Count(), Count()
    whole = channels = 0
    for s, f in zip(S, P):
        fr = s["label"].mean(1)
        a, b = (fr > 0) & (fr < 0.9) & s["ok"], (fr >= 0.9) & s["ok"]
        part.add(f, s["label"], a); full.add(f, s["label"], b)
        channels += int(a.sum()); whole += int((f[a].mean(1) >= 0.9).sum())
    r = dict(partly_affected_channels=part.out(), always_on_channels=full.out(),
             share_of_rfi_bins_in_always_on_channels=(full.tp + full.fn) / (full.tp + full.fn + part.tp + part.fn),
             n_partly_affected_channels=channels, partly_affected_channels_flagged_whole=whole)
    Path(sys.argv[2], "partial_channels.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
