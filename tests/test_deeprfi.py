import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deeprfi import prep, sim  # noqa: E402
from deeprfi.model import BinUNet  # noqa: E402
from deeprfi.sumthreshold import sumthreshold  # noqa: E402

T = sim.load_templates()


@pytest.mark.parametrize("shape", [(256, 256), (512, 1024), (100, 333), (17, 50)])
def test_any_size(shape):
    with torch.no_grad():
        assert BinUNet().eval()(torch.randn(1, 3, *shape)).shape == (1, *shape)


def test_label_is_exactly_the_injected_rfi():
    for seed in range(20):
        s = sim.make_subint(np.random.default_rng(seed), T, 64, 128)
        assert (s["label"] == ((s["rfi"] >= sim.LABEL_SIGMA) & s["valid"][:, None])).all()
        assert ((s["kind"] > 0) == s["label"]).all()


def test_no_channel_rule():
    """A sporadic burst labels only its own bins, never the whole row."""
    fr = []
    for seed in range(40):
        s = sim.make_subint(np.random.default_rng(seed), T, 64, 128, families=["sporadic"], strength=20)
        rows = s["label"].any(1)
        if rows.any():
            fr.append(s["label"][rows].mean())
    assert np.median(fr) < 0.5


@pytest.mark.parametrize("fam", ["narrowband", "broadband", "sporadic"])
def test_strength_is_the_peak(fam):
    pk = [sim.make_subint(np.random.default_rng(i), T, 64, 256, families=[fam], strength=10)["rfi"].max() for i in range(20)]
    assert 4 < np.median(pk) < 16


def test_pulse_snr():
    for snr in (20, 200):
        out = []
        for i in range(30):
            rng = np.random.default_rng(i)
            f = 1400 + np.arange(128) * 1.0
            p, _ = sim.make_pulse(rng, None, f, 1464, 256, snr)
            prof = p.sum(0)
            out.append(prof.sum() / np.sqrt(128 * prof.sum() / prof.max()))
        assert np.allclose(out, snr, rtol=1e-6)


def test_flatten_ignores_gain_and_level_but_keeps_carrier():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((128, 256)); x[40:43] += 10
    g = np.linspace(1, 2, 128)[:, None]
    y, _ = prep.flatten((x + 30) * g * 7 + 100)
    assert abs(np.median(y[41]) - 10) < 2 and abs(np.median(y[90])) < 0.7


def test_sumthreshold():
    rng = np.random.default_rng(0)
    y = rng.standard_normal((64, 128)); y[20, 30:60] += 4; y[:, 100] += 4; y[5, 126:] += 20; y[5, :2] += 20
    f = sumthreshold(y, 6)
    assert f[20, 32:58].mean() > 0.9 and f[:, 100].mean() > 0.9 and f[5, [126, 127, 0, 1]].all()
    assert sumthreshold(rng.standard_normal((64, 128)), 6).mean() < 0.01
