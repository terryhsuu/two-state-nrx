# StatefulNRX

**A neural receiver for the 5G NR uplink that keeps an internal state from slot to slot.**

Most neural receivers estimate the channel anew in every slot and discard it when the slot ends, although a
user transmits in consecutive slots over a channel that changes only gradually. StatefulNRX extends the
convolutional receiver [DeepRx](https://arxiv.org/abs/2005.01494) with a small state, which it
updates with every slot:

- a **fast state**, an estimate of the channel with its error variance. It is predicted for the next
  slot as in a Kalman filter, and re-estimated in every slot from the pilots and the detected data symbols;
- a **slow state**, the statistics of the channel accumulated over the slots, such as the Doppler spread. It
  adapts the network and the prediction to them.

This repository contains the receiver, trained weights, the link simulation, and all code to train and
evaluate it.

![Block diagram of StatefulNRX](assets/architecture.png)

## Results

64-QAM, 4 receive antennas, 12 PRBs, 1–120 km/h, 5G LDPC code of rate 0.9. DeepRx is trained on the same data
for the same number of updates. All numbers are means over three training seeds.

| | 1 DMRS symbol per slot | 2 DMRS symbols per slot |
|---|---|---|
| Bit errors compared with DeepRx | **−13 %** | −4 % |
| SNR for 1 % BLER: DeepRx → StatefulNRX | 24.9 → **24.4 dB** | 24.1 → 24.1 dB |

- **The state can largely replace a pilot.** With one DMRS symbol per slot, StatefulNRX is within 0.3 dB of
  DeepRx with two.
- **It helps most at high speed.** With one DMRS symbol, DeepRx makes 1.5 times as many bit errors at 120 km/h
  and 1.9 times as many at 250 km/h, about twice the highest speed in training.
- **It is small.** The state has 1,577 numbers per user, and the receiver needs 1.5 % more operations than
  DeepRx.

![Block error rate against SNR](assets/bler.png)

*Grey: outside the SNR range of the training. The curves end where no slot failed. The genie knows the true channel
statistics, but it uses pilots only.*

<p align="center"><img src="assets/speed.png" width="55%" alt="BER gain against UE speed"></p>

More results, with confidence intervals and an analysis of what the two states contain, are in
[docs/results.md](docs/results.md).

## Installation

Python 3.11 or newer. The simulation uses [Sionna](https://nvlabs.github.io/sionna/) 2, which is installed
together with PyTorch:

```bash
git clone <URL of this repository>
cd statefulnrx
pip install -e ".[plots,test]"
```

A GPU is recommended for the evaluation (2 GB of memory are enough) and needed for the training (20 GB). The quick
start also runs on a CPU.

## Quick start

```bash
python scripts/quickstart.py --dmrs 1 --speed 120 --snr 28.5
```

simulates four sessions of 32 slots and detects them with both trained receivers:

```
4 sessions of 32 slots: 1 DMRS symbol(s) per slot, 120 km/h, SNR 28.5 dB

bit error rate      slot 0   slots 1-7  slots 8-31       all
DeepRx            4.14e-03    5.56e-03    8.23e-03  7.52e-03   (0.6 s)
StatefulNRX       4.72e-03    3.15e-03    4.80e-03  4.44e-03   (0.5 s)

error of the predicted channel (NMSE, 0 dB: no information)
  symbol 0: -14.8 dB  symbol 4: -7.4 dB  symbol 8: -3.7 dB  symbol 13: -1.0 dB
```

In slot 0 there is no state yet. (A CPU simulates other sessions than a GPU, so its numbers differ.)

## Using the receiver

```python
import torch
from statefulnrx import load_receiver
from statefulnrx.features import make_features
from statefulnrx.testsets import test_set

device = "cuda:0" if torch.cuda.is_available() else "cpu"
receiver = load_receiver("checkpoints/statefulnrx_s0.pt", device)

# Two sessions of the test set with one DMRS symbol per slot.
batch = test_set("1dmrs").generator(device).batch([0, 1])
features = make_features(batch)                 # features.x: [2 users, 32 slots, 22, 14, 144]

state = None                                    # start of a session
with torch.no_grad():
    for t in range(32):
        # One slot in, its LLRs [2, 1, 6, 14, 144] and the new state out.
        llr, state = receiver(features.x[:, t:t + 1], state)

print(state.channel.shape)                      # [2, 8, 144]: channel at the end of the slot
```

A positive LLR means that the bit is more likely 1. The receivers themselves need only PyTorch. To feed your
own signals, build the 22 input channels described in
[docs/architecture.md](docs/architecture.md#input).

## Trained receivers

| file in `checkpoints/` | receiver |
|---|---|
| `statefulnrx_s0.pt`, `_s1`, `_s2` | StatefulNRX, training seeds 0–2 |
| `deeprx_s0.pt`, `_s1`, `_s2` | DeepRx with the same training, the reference in all comparisons |

They are for 64-QAM, 12 PRBs (144 subcarriers), 30 kHz subcarrier spacing and 4 receive antennas.

## Training and reproducing the results

```bash
bash scripts/train_all.sh 0        # both receivers from scratch, seed 0: about 8 h on an RTX A5000
bash scripts/evaluate_all.sh       # all error counts behind the tables and figures: about 1 h
python scripts/make_tables.py      # the tables of docs/results.md
python scripts/make_figures.py     # the figures above
```

The error counts are included in `results/`, so the last two commands also work without a GPU.

## Documentation

| | |
|---|---|
| [docs/architecture.md](docs/architecture.md) | How the receiver works: every step with its equations and tensor shapes, and the reasons for the design |
| [docs/simulation.md](docs/simulation.md) | The link simulation: parameters, SNR definition, data format, generating your own sessions |
| [docs/training.md](docs/training.md) | Training stages, loss, optimiser, logs |
| [docs/evaluation.md](docs/evaluation.md) | Test sets, metrics, LMMSE references, evaluating your own receiver |
| [docs/results.md](docs/results.md) | All results in tables |

```
statefulnrx/            the Python package
  models/               StatefulNRX and DeepRx
  simulation/           sessions: OFDM link, pilots, time-varying channel
  features.py           received grid -> input of the receivers, and training targets
  train.py              training stages and losses
  testsets.py           the test sets of the paper
  evaluate.py           bit and block error counts
  metrics.py            BER, BLER, gains and confidence intervals
  coding.py             5G LDPC decoding
  classical.py          LMMSE reference receivers
  analysis.py           what the two states contain
scripts/                quick start, training, evaluation, tables and figures
tests/                  test suite (pytest)
checkpoints/  results/  assets/  docs/
```

Run the tests with `pytest` (less than a minute, no GPU needed).

## Limitations

- **Simulation only**, with ideal synchronisation, one user and one layer
  ([details](docs/simulation.md#simplifications)).
- **The state assumes consecutive slots, a continuous phase and a gradually changing channel.** If this is
  interrupted, for example by a gap in the schedule, a phase jump or an abrupt change of the channel, the state
  is misleading until the next update, and StatefulNRX can be worse than DeepRx. It was not trained for such
  cases.
- **In the first slot of a session there is no state.** There, StatefulNRX makes 3 % (two DMRS symbols) to 10 %
  (one) more bit errors than DeepRx.
- **Speeds above 250 km/h are outside its range**, and with one DMRS symbol neither receiver decodes reliably at
  180 km/h and above at code rate 0.9.
- **Research code.** It is not optimised and does not run in real time: a slot of 0.5 ms takes 5 ms for one user
  and 20 ms for 16 users on an RTX A5000.

## Citation

```bibtex
@misc{statefulnrx2026,
  title  = {Design of an Inter-Slot Recurrent Neural Receiver for {5G} {NR} Uplink},
  author = {<author>},
  year   = {2026}
}
```

StatefulNRX builds on DeepRx:

```bibtex
@article{honkala2021deeprx,
  title   = {{DeepRx}: Fully Convolutional Deep Learning Receiver},
  author  = {Honkala, Mikko and Korpi, Dani and Huttunen, Janne M. J.},
  journal = {IEEE Transactions on Wireless Communications},
  volume  = {20},
  number  = {6},
  pages   = {3925--3940},
  year    = {2021}
}
```

## License

[GNU Affero General Public License v3.0](LICENSE). The simulation uses
[Sionna](https://github.com/NVlabs/sionna) (Apache License 2.0).
