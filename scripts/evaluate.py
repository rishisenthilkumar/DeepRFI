#!/usr/bin/env python
"""Compare per-bin flags with the injected per-bin labels, for the U-Net and for SumThreshold.

  python scripts/evaluate.py weights/deeprfi.pt results/ [scale]      (scale 0.05 = quick check)

Every number is strict: a bin counts as RFI only if the injected RFI in that bin is >= 1 sigma,
there is no tolerance around edges and nothing is ignored except dead channels.
Test sub-ints use seeds that training and validation never use.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deeprfi import prep, sim  # noqa: E402
from deeprfi.model import load, predict  # noqa: E402
from deeprfi.sumthreshold import remove_pulse, sumthreshold  # noqa: E402

STRENGTHS = [3, 5, 10, 20, 50]
SNRS = [5, 10, 30, 100, 300, 1000]
CHI = [(c, m) for m in (4, 16, 64) for c in (4, 5, 6, 7, 8, 10, 12, 15)]   # (chi1, longest run), tuned on 200 sub-ints


def make(job):
    seed, kw = job
    torch.set_num_threads(1)
    s = sim.make_subint(np.random.default_rng(seed), sim.load_templates(), **kw)
    y, ok = prep.flatten(s["data"], s["valid"])
    s["flat"], s["ok"], s["nopulse"] = y, ok, remove_pulse(y, ok)
    s["x"] = prep.model_input(s["data"], s["valid"])
    return s


def st(job):
    y, (chi, run) = job
    return sumthreshold(y, chi, max_run=run)


class Count:
    def __init__(self):
        self.tp = self.fp = self.fn = self.n = 0
        self.f1s = []

    def add(self, p, y, v):
        p, y = p[v], y[v]
        tp, fp, fn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum())
        self.tp += tp; self.fp += fp; self.fn += fn; self.n += y.size
        if y.any():
            self.f1s.append(2 * tp / (2 * tp + fp + fn))

    def out(self):
        neg = self.n - self.tp - self.fn
        return dict(precision=self.tp / max(self.tp + self.fp, 1), recall=self.tp / max(self.tp + self.fn, 1),
                    f1=2 * self.tp / max(2 * self.tp + self.fp + self.fn, 1), false_flag_rate=self.fp / max(neg, 1),
                    median_image_f1=float(np.median(self.f1s)) if self.f1s else None, bins=self.n)


def main():
    w, out = sys.argv[1], Path(sys.argv[2])
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model, thr = load(w)
    base = 900_000_000
    jobs = []

    def add(name, n, **kw):
        for _ in range(max(6, round(n * scale))):
            jobs.append((name, (base + len(jobs), kw)))
    add("val", 200)                                                     # only to tune SumThreshold
    add("seen pulsars", 800)
    add("J0740+6620", 200, pool=["J0740+6620"])
    add("Vela", 200, pool=["J0835-4510"])
    add("512x512", 80, nchan=512, nbin=512)
    add("300x700", 60, nchan=300, nbin=700)
    for f in sim.KIND_ID:
        for S in STRENGTHS:
            add(f"grid|{f}|{S}", 50, families=[f], strength=S, snr=100)
    for q in SNRS:
        add(f"clean|{q}", 50, families=[], snr=q)
    names = [j[0] for j in jobs]
    with ProcessPoolExecutor(4) as ex:
        S = list(ex.map(make, [j[1] for j in jobs], chunksize=16))
        prob = [None] * len(S)
        by = {}
        for i, s in enumerate(S):
            by.setdefault(s["x"].shape, []).append(i)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for idx in by.values():
                for k, p in zip(idx, predict(model, np.stack([S[i]["x"] for i in idx]))):
                    prob[k] = p
        print("predicted", len(S), flush=True)
        vi = [i for i, n in enumerate(names) if n == "val"]
        tuned = {}
        for key in ("flat", "nopulse"):
            sc = {}
            for c in CHI:
                C = Count()
                for i, f in zip(vi, ex.map(st, [(S[i][key], c) for i in vi], chunksize=8)):
                    C.add(f, S[i]["label"], S[i]["ok"])
                sc[c] = C.out()["f1"]
            tuned[key] = max(sc, key=sc.get)
        F = {"U-Net": [p > thr for p in prob]}
        for key, nm in (("nopulse", "SumThreshold, pulse subtracted"), ("flat", "SumThreshold")):
            F[nm] = list(ex.map(st, [(s[key], tuned[key]) for s in S], chunksize=8))
    res = {"threshold": thr, "sumthreshold_chi1_and_longest_run": tuned, "sets": {}}
    for nm, fl in F.items():
        for n in dict.fromkeys(names):
            if n == "val":
                continue
            C, on = Count(), [0, 0]
            for i, m in enumerate(names):
                if m == n:
                    C.add(fl[i], S[i]["label"], S[i]["ok"])
                    if n.startswith("clean"):
                        q = fl[i][S[i]["ok"]][:, S[i]["onpulse"]]
                        on[0] += int(q.sum()); on[1] += q.size
            r = C.out()
            if n.startswith("clean"):
                r["on_pulse_false_flag_rate"] = on[0] / max(on[1], 1)
            res["sets"].setdefault(n, {})[nm] = r
    main_i = [i for i, n in enumerate(names) if n in ("seen pulsars", "J0740+6620", "Vela")]
    edges = [1, 2, 3, 5, 10, 1e9]
    det = {}
    for nm, fl in F.items():
        C = Count()
        hit, tot, fam = np.zeros(5), np.zeros(5), {k: [0, 0] for k in sim.KINDS.values()}
        near = far = 0
        for i in main_i:
            s, f = S[i], fl[i]
            C.add(f, s["label"], s["ok"])
            y = s["label"] & s["ok"][:, None]
            b = np.digitize(s["rfi"][y], edges) - 1
            hit += np.bincount(b, f[y], 5); tot += np.bincount(b, minlength=5)
            for k, v in sim.KINDS.items():
                q = y & (s["kind"] == k)
                fam[v][0] += int(f[q].sum()); fam[v][1] += int(q.sum())
            fp = f & ~y & s["ok"][:, None]
            d = binary_dilation(y, np.ones((3, 3)))
            near += int((fp & d).sum()); far += int((fp & ~d).sum())
        det[nm] = dict(all=C.out(), recall_by_bin_strength=dict(zip(["1-2", "2-3", "3-5", "5-10", ">10"], (hit / tot).tolist())),
                       share_of_rfi_bins=dict(zip(["1-2", "2-3", "3-5", "5-10", ">10"], (tot / tot.sum()).tolist())),
                       recall_by_family={k: a / max(b, 1) for k, (a, b) in fam.items()},
                       false_flags_touching_rfi=near / max(near + far, 1))
    res["main_test"] = det
    # what whole-channel zapping would cost, even with perfect knowledge of the labels
    lost = clean = 0
    for i in main_i:
        y, ok = S[i]["label"], S[i]["ok"]
        c = ~y & ok[:, None]
        clean += int(c.sum()); lost += int((c & y.any(1)[:, None]).sum())
    res["clean_bins_lost_by_perfect_channel_zapping"] = lost / clean
    (out / "results.json").write_text(json.dumps(res, indent=1))
    ex_i = [i for i in main_i if len({e["family"] for e in S[i]["meta"]["events"]}) == 3]
    pick = [i for i in ex_i if names[i] == "seen pulsars"][:3] + [next(i for i in ex_i if names[i] == n) for n in ("J0740+6620", "Vela")]
    np.savez_compressed(out / "examples.npz", **{f"{k}_{j}": v for j, i in enumerate(pick) for k, v in dict(
        flat=S[i]["flat"], label=S[i]["label"], ok=S[i]["ok"], prob=prob[i], freqs=S[i]["freqs"], flags=F["U-Net"][i],
        st=F["SumThreshold, pulse subtracted"][i], meta=json.dumps(S[i]["meta"])).items()}, n=len(pick))
    for nm in F:
        a = det[nm]["all"]
        print(nm, {k: round(a[k], 4) for k in ("precision", "recall", "f1", "false_flag_rate", "median_image_f1")})


if __name__ == "__main__":
    main()
