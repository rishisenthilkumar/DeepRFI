"""Per-bin U-Net: (B, 3, nchan, nbin) -> (B, nchan, nbin) logits. No channel output.

What makes it suited to per-bin masks:
  * two residual blocks at full resolution on each side, and the raw input joined again before the
    last one, so one-bin and one-channel edges are not blurred by the down/up-sampling;
  * strip context at every level: averages along each whole channel and each whole phase column, so
    a weak carrier or a vertical pulse is recognised from all its bins, but the decision stays per bin;
  * circular padding in phase; zero padding in frequency. Any nchan x nbin works.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def pad(x, f, p):
    if p:
        x = torch.cat([x[..., -p:], x, x[..., :p]], -1)
    return F.pad(x, (0, 0, f, f)) if f else x


class Res(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(ci, co, 3, bias=False), nn.Conv2d(co, co, 3, bias=False)
        self.n1, self.n2 = nn.GroupNorm(8, co), nn.GroupNorm(8, co)
        self.skip = nn.Conv2d(ci, co, 1, bias=False) if ci != co else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(pad(x, 1, 1))))
        return F.silu(self.n2(self.c2(pad(h, 1, 1))) + self.skip(x))


class Strip(nn.Module):
    """Adds row (channel) and column (phase) averages back to every bin."""

    def __init__(self, c):
        super().__init__()
        self.row, self.col = nn.Conv2d(c, c, (5, 1), groups=c), nn.Conv2d(c, c, (1, 5), groups=c)
        self.mix = nn.Conv2d(3 * c, c, 1)

    def forward(self, x):
        r = self.row(pad(x.mean(-1, keepdim=True), 2, 0)).expand_as(x)
        c = self.col(pad(x.mean(-2, keepdim=True), 0, 2)).expand_as(x)
        return x + F.silu(self.mix(torch.cat([x, r, c], 1)))


class BinUNet(nn.Module):
    def __init__(self, in_ch=3, chs=(16, 32, 64, 96, 128)):
        super().__init__()
        self.chs, self.m = chs, 2 ** (len(chs) - 1)
        self.stem = nn.Sequential(Res(in_ch, chs[0]), Strip(chs[0]))
        self.down = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2) for a, b in zip(chs, chs[1:]))
        self.enc = nn.ModuleList(nn.Sequential(Res(c, c), Strip(c)) for c in chs[1:])
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in zip(chs, chs[1:]))
        self.dec = nn.ModuleList(Res(2 * c, c) for c in chs[:-1])
        self.last = Res(chs[0] + in_ch, chs[0])
        self.out = nn.Conv2d(chs[0], 1, 1)
        nn.init.constant_(self.out.bias, -3.0)

    def forward(self, x):
        Fr, P = x.shape[-2:]
        P2, F2 = -(-P // self.m) * self.m, -(-Fr // self.m) * self.m
        if P2 != P:                                    # continue circularly in phase
            x = x.repeat(1, 1, 1, -(-P2 // P))[..., :P2]
        x = F.pad(x, (0, 0, 0, F2 - Fr))
        h = self.stem(x)
        sk = []
        for d, e in zip(self.down, self.enc):
            sk.append(h)
            h = e(d(h))
        for u, d, s in zip(reversed(self.up), reversed(self.dec), reversed(sk)):
            h = d(torch.cat([u(h), s], 1))
        return self.out(self.last(torch.cat([h, x], 1)))[:, 0, :Fr, :P]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def load(path):
    c = torch.load(path, map_location="cpu", weights_only=True)
    m = BinUNet(chs=tuple(c["chs"]))
    m.load_state_dict(c["model"])
    return m.eval(), float(c.get("threshold", 0.5))


@torch.no_grad()
def predict(model, x):
    """x (N, 3, F, P) numpy or a list of (3, F, P) of one shape -> probabilities (N, F, P)."""
    dev = next(model.parameters()).device
    return torch.cat([torch.sigmoid(model(torch.as_tensor(x[i:i + 8]).to(dev)).float()).cpu()
                      for i in range(0, len(x), 8)]).numpy()
