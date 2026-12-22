"""Train on sub-ints generated on the fly (each one is used once). Resumable."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import prep, sim
from .model import BinUNet, n_params, predict

SIZES = [128, 192, 256, 384, 512]


class Stream(torch.utils.data.IterableDataset):
    """Batches of one random image size; about `budget` bins per batch."""

    def __init__(self, seed, budget):
        self.seed, self.budget = seed, budget

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0])
        T = sim.load_templates()
        while True:
            f, p = (256, 256) if rng.random() < 0.5 else (int(rng.choice(SIZES)), int(rng.choice(SIZES)))
            n = max(1, round(self.budget / (f * p)))
            S = [sim.make_subint(rng, T, f, p) for _ in range(n)]
            yield (np.stack([prep.model_input(s["data"], s["valid"]) for s in S]),
                   np.stack([s["label"] for s in S]).astype(np.float32), np.stack([s["valid"] for s in S]))


def loss_fn(lg, y, valid):
    w = valid[:, :, None].float().expand_as(y)
    bce = (F.binary_cross_entropy_with_logits(lg, y, reduction="none") * w).sum() / w.sum()
    p = torch.sigmoid(lg) * w
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce, dice


def prf(p, y):
    tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
    return dict(P=float(tp / max(tp + fp, 1)), R=float(tp / max(tp + fn, 1)), F1=float(2 * tp / max(2 * tp + fp + fn, 1)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--budget", type=int, default=8 * 256 * 256, help="bins per step")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--nval", type=int, default=300)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast (2x faster on CPUs with AMX, and on GPUs)")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    model = BinUNet().to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    step, best, hist, ck = 0, -1.0, [], run / "last.pt"
    if ck.exists():
        c = torch.load(ck, map_location=a.device, weights_only=True)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        step, best, hist = c["step"], c["best"], c["hist"]
    T, rng = sim.load_templates(), np.random.default_rng(10_000_019)
    V = [sim.make_subint(rng, T) for _ in range(a.nval)]
    Vx = [prep.model_input(s["data"], s["valid"]) for s in V]
    Vy, Vv = np.stack([s["label"] for s in V]), np.stack([s["valid"] for s in V])
    dl = torch.utils.data.DataLoader(Stream(1000 + step, a.budget), batch_size=None, num_workers=a.workers,
                                     prefetch_factor=8 if a.workers else None)
    print(f"params {n_params(model):,} from step {step}", flush=True)
    t0, tot, n = time.time(), np.zeros(2), 0
    for x, y, v in dl:
        if step >= a.steps:
            break
        model.train()
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (step + 1) / 200) * (0.5 * (1 + math.cos(math.pi * step / a.steps)) + 0.01)
        with torch.autocast(torch.device(a.device).type, dtype=torch.bfloat16, enabled=a.bf16):
            lg = model(x.to(a.device))
        bce, dice = loss_fn(lg.float(), y.to(a.device), v.to(a.device))
        opt.zero_grad()
        (bce + 0.5 * dice).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step, n = step + 1, n + 1
        tot += [bce.item(), dice.item()]
        if step % a.val_every == 0 or step == a.steps:
            model.eval()
            p = predict(model, np.stack(Vx))
            m = np.repeat(Vv[:, :, None], p.shape[2], 2)
            s = {t: prf(p[m] > t, Vy[m]) for t in np.round(np.arange(0.2, 0.81, 0.05), 2)}
            t = max(s, key=lambda k: s[k]["F1"])
            rec = dict(step=step, min=round((time.time() - t0) / 60, 1), bce=round(tot[0] / n, 4), dice=round(tot[1] / n, 4),
                       thr=float(t), **{k: round(q, 4) for k, q in s[t].items()})
            hist.append(rec); tot[:] = 0; n = 0
            print(json.dumps(rec), flush=True)
            if s[t]["F1"] > best:
                best = s[t]["F1"]
                torch.save(dict(model=model.state_dict(), chs=list(model.chs), threshold=float(t), step=step), run / "best.pt")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, best=best, hist=hist), ck)
            (run / "history.json").write_text(json.dumps(hist, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
