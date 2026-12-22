# DeepRFI: results

2026-12-22. Everything here is simulated. The model has not been run on real archives yet.

## Main result

Test set: 1,200 new sub-ints of 256 x 256 with 0 to 6 RFI sources each, pulse S/N 5 to 1000.
200 of them are J0740+6620 and 200 are Vela, which were never used in training.

| method | precision | recall | F1 | clean bins wrongly flagged |
|---|---|---|---|---|
| **DeepRFI (U-Net)** | **0.972** | **0.960** | **0.966** | **0.13 %** |
| SumThreshold, pulse subtracted first | 0.875 | 0.836 | 0.855 | 0.56 % |
| SumThreshold | 0.633 | 0.838 | 0.721 | 2.28 % |

The score is strict: a bin counts as RFI only if at least 1 sigma of RFI was injected in that bin,
with no tolerance at edges. 86 % of the U-Net's false flags are bins that touch real RFI.

![examples](results/fig_examples.png)

The examples are the first test sub-ints that contain all three RFI types, not a selection of good ones.

## It flags bins, not channels

| | |
|---|---|
| F1 in channels where RFI covers only part of the turn | 0.963 |
| clean bins wrongly flagged in those channels | 0.27 % |
| those channels flagged (almost) whole by mistake | 10 of 69,902 |
| clean bins that zapping every affected channel would throw away, even with perfect knowledge | 43 % |

23 % of the RFI bins are in always-on carriers, where the whole channel is correctly RFI. (600 of
the test sub-ints; `scripts/partial_channels.py`. The 43 % is for all 1,200 and is large
because one broadband burst touches every channel it crosses.)

## By RFI type and strength

One source per sub-int, pulse S/N 100, 50 sub-ints per point. F1 per bin:

| peak strength (sigma per bin) | 3 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|
| narrowband, U-Net | 0.94 | 0.95 | 0.98 | 0.99 | 0.99 |
| narrowband, SumThreshold | 0.80 | 0.74 | 0.86 | 0.86 | 0.91 |
| broadband, U-Net | 0.90 | 0.95 | 0.97 | 0.96 | 0.98 |
| broadband, SumThreshold | 0.64 | 0.80 | 0.78 | 0.83 | 0.87 |
| sporadic, U-Net | 0.88 | 0.93 | 0.93 | 0.97 | 0.97 |
| sporadic, SumThreshold | 0.42 | 0.53 | 0.54 | 0.62 | 0.66 |

(SumThreshold with the pulse subtracted.)

![strength](results/fig_strength.png)

What it misses is mostly the faint skirts of sources: recall is 0.77 for bins with 1 to 2 sigma of
RFI, 0.96 for 2 to 3 sigma and 0.98 or more above 3 sigma.

## Is the pulse safe?

Sub-ints with a pulse and no RFI, 50 per point. Share of on-pulse bins wrongly flagged:

| pulse S/N | 5 | 10 | 30 | 100 | 300 | 1000 |
|---|---|---|---|---|---|---|
| U-Net | 0 | <0.001 % | 0.003 % | 0.001 % | 0.006 % | 0.17 % |
| SumThreshold, pulse subtracted | 0.10 % | 0.07 % | 0.28 % | 0.32 % | 1.5 % | 8.4 % |

![pulse](results/fig_pulse_safety.png)

## Unseen pulsars and other sizes

| test | sub-ints | precision | recall | F1 |
|---|---|---|---|---|
| J0740+6620 (never trained on) | 200 | 0.965 | 0.944 | 0.954 |
| Vela (never trained on) | 200 | 0.973 | 0.965 | 0.969 |
| 512 x 512 | 80 | 0.982 | 0.969 | 0.975 |
| 300 x 700 | 60 | 0.984 | 0.968 | 0.976 |

## How it was made

- **Data.** One sub-int per image: a pulse at a chosen S/N (synthetic shapes and real pulsar
  profiles), unit noise, system level and bandpass, sometimes a dead block. RFI comes from
  `rfinject`, 3 to 50 sigma peak per bin, not dedispersed, so broadband bursts are curved.
  Narrowband: 1 to 10 channels, always on, periodic or switching. Broadband: single or periodic
  impulses over all or part of the band. Sporadic: short bumps or spikes in a few channels.
- **Model.** Residual U-Net, 1.25 million parameters, one output per bin. Averages along whole
  channels and whole phase columns are fed back to every bin, and the raw input joins again
  before the last block to keep edges sharp. Phase wraps around.
- **Training.** 6,000 steps, about 53,000 sub-ints, each used once, cross-entropy plus Dice loss,
  2 h 5 min on 4 CPU cores. Validation F1 was 0.963 at step 4,500 and 0.965 at the end, so
  longer training would add little. Flagging threshold 0.55, tuned on 300 validation sub-ints.
- **SumThreshold.** Offringa et al. 2010, implemented in this repository, not AOFlagger. Its threshold and
  longest run were tuned on 200 separate sub-ints. It has no baseline fit beyond the shared flattening.

## Limits

- Real RFI and real bandpasses will differ from `rfinject`. Expect lower scores on real archives
  until it is checked there, ideally on a few hand-labelled sub-ints.
- A weak carrier (about 3 sigma) at the band edge or under a very bright pulse can be missed; the
  second example shows one.
- The outermost channel of the band is sometimes flattened badly (it can sit several sigma off).
- PSRCHIVE weights are per channel, so per-bin flags need a per-bin mask or replacement step
  downstream. `predict.py` writes the mask as an array.
