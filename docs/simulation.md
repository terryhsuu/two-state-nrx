# Simulation

Training and test data are generated on the fly by [`statefulnrx/simulation`](../statefulnrx/simulation)
with [Sionna](https://nvlabs.github.io/sionna/). Nothing has to be downloaded.

- [Sessions](#sessions)
- [Signal model](#signal-model)
- [Parameters](#parameters)
- [Pilots](#pilots)
- [SNR](#snr)
- [Random numbers and splits](#random-numbers-and-splits)
- [Data format](#data-format)
- [Generating your own sessions](#generating-your-own-sessions)
- [Simplifications](#simplifications)

## Sessions

The unit of data is a **session**: one user, one continuous realisation of the channel and 32
consecutive slots (16 ms). A receiver with a state can only learn from such sequences. If the channel
were drawn anew for every slot, a state would be useless.

A session is modulated into one waveform, sent through a time-varying channel, and demodulated as a
whole. The channel is never reset at a slot boundary, and interference between OFDM symbols and
between subcarriers appears as in reality.

## Signal model

On the RE of slot $`l`$, OFDM symbol $`s`$ and subcarrier $`k`$:

```math
\mathbf y = \mathbf h\, g_l\, x + \mathbf n
```

- $`x`$: QAM symbol of unit average energy, or a pilot of unit modulus;
- $`\mathbf h`$: channel to the 4 receive antennas, unit average power over the session;
- $`g_l`$: slowly changing path loss, the unknown phase of the receiver's oscillator (constant over the
  session), and the scaling of the session to unit average received power;
- $`\mathbf n`$: white Gaussian noise.

`make_features` returns $`\mathbf h\,g_l`$ as `channel`. This is the training target and the reference for
all channel errors.

The product $`\mathbf h\,g_l\,x`$ explains the noise-free signal up to an error of about −34 dB at 30 km/h and
−32 dB at 120 km/h. This remainder comes from the processing of the waveform, in part from the change of
the channel within an OFDM symbol. It acts like additional noise and affects all receivers alike.

## Parameters

Everything below is drawn once per session.

| parameter | training | test (standard sets) |
|---|---|---|
| carrier frequency, subcarrier spacing | 3.5 GHz, 30 kHz | same |
| bandwidth, slot | 12 PRB (144 subcarriers), 14 OFDM symbols (0.5 ms) | same |
| antennas | 1 transmit, 4 receive | same |
| channel model | TDL-A / B / C / D of 3GPP TR 38.901, with probability 0.3 / 0.25 / 0.3 / 0.15 | same |
| RMS delay spread | uniform, 30–300 ns | same |
| UE speed | log-uniform, 1–120 km/h (Doppler up to 389 Hz) | same |
| receive correlation | one-ring model, half-wavelength linear array, angle of arrival −60° to 60°, angular spread 3–15° | same |
| path-loss drift | 0–2 dB peak to peak over the session | same |
| SNR per RE | uniform, 18.5–33.5 dB (64-QAM), −0.5–23.5 dB (16-QAM stages) | 18.5–33.5 dB |
| DMRS symbols per slot | 1 or 2, equally likely | 1 or 2, fixed per test set |
| DMRS comb | 2 / 4 / 8 / 16 / 24 with probability 0.2 / 0.15 / 0.15 / 0.25 / 0.25 | 2 (NR type 1) |
| DMRS comb offset | constant, or shifted from slot to slot (equally likely) | constant |

The wide mix of pilot patterns in training makes one receiver work for all of them. All reported results
use the NR pattern with comb 2 and a constant offset. The further test sets (fixed SNR, fixed speed, other
channels) are listed in [evaluation.md](evaluation.md#test-sets).

## Pilots

With one DMRS symbol per slot, the pilots are on OFDM symbol 2; with two, on symbols 2 and 11. With
comb 2, every second subcarrier of a DMRS symbol carries a pilot (72 of 144). **The other subcarriers of a
DMRS symbol carry data.** A slot has 1,944 data REs with one DMRS symbol and 1,872 with two.

The pilot values are a Zadoff–Chu sequence with a random root per session. They replace the
pseudo-random QPSK sequence of the NR standard.

## SNR

All SNRs are **per RE and receive antenna**, averaged over the session: the average power of
$`\mathbf h g_l x`$ over the variance of $`\mathbf n`$. The SNR of a single slot differs from this value
because of fading and path loss.

The simulation adds the noise to the time-domain signal, where the SNR is 2.5 dB lower: the signal
occupies 144 of 256 FFT bins, the noise all of them. `SNR_RE_OFFSET_DB` converts between the two.

## Random numbers and splits

`SessionGenerator(config, split).generate(i)` always returns the same session. It depends only on the
seed of the configuration, the split (a name such as `"train"` or `"test"`) and the index `i`. This has
three consequences:

- Receivers can be compared on identical sessions, in training and in testing.
- Different splits never share a session.
- Test sets that differ only in the SNR, the speed or the number of DMRS symbols are paired: session `i`
  has the same delay profile, angles and phase in all of them.

The released code generates the very sessions of the paper. For this reason a few random numbers are
drawn and discarded (`_skip_unused_draws` in `session.py`). With PyTorch 2.9.1 and Sionna 2.0.1 on an RTX A5000,
the sessions are identical in every bit. With PyTorch 2.16.0 and Sionna 2.2.1 they agree up to rounding errors.

> A CPU and a GPU have different random number generators in PyTorch. The parameters of session `i` are the
> same on both, but the bits, the fading and the noise differ. The paper's sessions are those of a GPU.

## Data format

`SessionGenerator.batch(indices)` returns a `SessionBatch` (`B` sessions, `L` slots, `S` OFDM symbols,
`K` subcarriers, `R` antennas):

| field | shape | content |
|---|---|---|
| `y` | `[B, L, S, K, R]` complex | received grid, unit average power per session |
| `bits` | `[B, L, n]` uint8 | transmitted bits, padded with zeros |
| `pilot_mask`, `data_mask` | `[B, L, S, K]` bool | which REs carry pilots and data |
| `pilots` | `[B, L, S, K]` complex | pilot values, 0 elsewhere |
| `snr_db` | `[B, L]` | measured SNR of every slot |
| `h` | `[B, L, S, K, R]` complex | true channel $`\mathbf h`$ |
| `y_noiseless` | as `y`, or None | only with `store_noiseless=True` |
| `info` | list of B dicts | speed, delay spread, channel model, SNR, noise power, slot gains, ... |

`make_features(batch)` turns it into the input of the receivers and the targets, see
[`features.py`](../statefulnrx/features.py).

## Generating your own sessions

```python
from statefulnrx.features import make_features
from statefulnrx.simulation import ChannelConfig, PilotConfig, SessionGenerator, SimulationConfig

config = SimulationConfig(
    snr_db=(25.0, 25.0),                                   # a fixed SNR
    channel=ChannelConfig(tdl_models=("E",), tdl_weights=None, speed_kmh=(50.0, 80.0)),
    pilots=PilotConfig(num_dmrs_symbols=(1,)),
    num_slots=64)
generator = SessionGenerator(config, split="my-experiment")
batch = generator.batch(range(16))
features = make_features(batch)                            # features.x: [16, 64, 22, 14, 144]
```

An RTX A5000 generates about 50 sessions of 32 slots per second.

## Simplifications

- One user, one layer, no interference from other users or cells.
- Ideal synchronisation: no carrier-frequency or timing offset, no other hardware effects.
- All slots of a session are consecutive uplink slots, and the phase is continuous across them. In NR,
  a user guarantees this only within a DMRS bundling window (TS 38.214).
- The statistics of the channel (speed, delay spread, angles) are constant within a session.
- The pilot sequence is not the one of the standard, see [Pilots](#pilots).
