# DeepRFI

**Per-bin RFI flagging for folded pulsar data.**

DeepRFI is a small U-Net (1.25 million parameters) that looks at one folded sub-integration,
frequency x phase, and gives every bin its own RFI probability. It does not flag whole channels.
It takes any number of channels and phase bins.

![examples](results/fig_examples.png)

It is trained only on simulations: one pulse at a chosen S/N plus known narrowband, broadband and
sporadic RFI injected with [rfinject](https://github.com/rishisenthilkumar/pulsar-rfi-injector),
so the label of every bin is exact. On 1,200 new simulated sub-ints:

| method | precision | recall | F1 |
|---|---|---|---|
| DeepRFI | 0.972 | 0.960 | 0.966 |
| SumThreshold, pulse subtracted first | 0.875 | 0.836 | 0.855 |

**It has not been tested on real archives yet.** Full results and limits are in [REPORT.md](REPORT.md).

## Install

    git clone https://github.com/rishisenthilkumar/DeepRFI
    cd DeepRFI
    pip install -e .

To simulate, train or run the tests you also need rfinject:

    pip install -e ".[sim]"
    python -m pytest -q tests

Reading PSRCHIVE archives needs its Python module: `conda install -c conda-forge psrchive`.

## Use

    # flag your own data: any nchan x nbin, .npz or PSRCHIVE archive
    python scripts/predict.py weights/deeprfi.pt obs.npz --out flags/

    # make one sub-int with chosen S/N and RFI, with its label and a plot
    python scripts/simulate.py demo.npz --snr 100 --narrowband 2 --broadband 1 --sporadic 2 --strength 10

    # train again (resumes if the run folder exists); --bf16 is about 2x faster on recent CPUs
    python -m deeprfi.train --run runs/a --steps 6000 --bf16

    # repeat the comparison with labels, and the figures
    python scripts/evaluate.py weights/deeprfi.pt results/
    python scripts/figures.py results/

Give `predict.py` dedispersed total-intensity data with the baseline **not** removed. Subtracting
each channel's baseline first hides always-on carriers.

## Files

| file | what it does |
|---|---|
| `deeprfi/sim.py` | one sub-int: pulse at a given S/N, RFI from rfinject, bandpass, exact label |
| `deeprfi/prep.py` | puts all channels on one noise scale (smooth in frequency, never per channel) |
| `deeprfi/model.py` | the U-Net |
| `deeprfi/train.py` | training; every sub-int is generated on the fly and used once |
| `deeprfi/sumthreshold.py` | SumThreshold (Offringa et al. 2010), the non-ML reference |
| `deeprfi/templates/` | pulse shapes used in the simulations |
| `weights/deeprfi.pt` | the trained model |

## Label

A bin is RFI if the injected RFI in that bin is at least 1 sigma of the noise. Everything else is
clean, including the bins right next to RFI. An always-on carrier therefore marks its whole
channel, because every bin really has RFI in it. Change `LABEL_SIGMA` in `sim.py` and retrain for
another definition.

## Credits

Pulse shapes are derived from profiles in the
[EPN database](https://psrweb.jb.man.ac.uk/epndb/) and, for J0740+6620, from the templates of
[InPTA DR2](https://github.com/inpta/InPTA.DR2). Please cite the original papers if you use them.
SumThreshold follows Offringa et al. 2010, MNRAS 405, 155.
