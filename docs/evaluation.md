# Evaluation

- [Evaluating receivers](#evaluating-receivers)
- [Test sets](#test-sets)
- [Metrics](#metrics)
- [Classical references](#classical-references)
- [Reproducing the paper](#reproducing-the-paper)
- [Output files](#output-files)
- [Evaluating your own receiver](#evaluating-your-own-receiver)

## Evaluating receivers

```bash
# The six released receivers on the two main test sets: about 5 minutes on an RTX A5000
python -m statefulnrx.evaluate --sets 2dmrs 1dmrs

# Selected receivers, all SNRs with one DMRS symbol, counts written to a file
python -m statefulnrx.evaluate --sets '1dmrs-snr*' \
    --receivers checkpoints/statefulnrx_s0.pt checkpoints/deeprx_s0.pt lmmse genie-lmmse \
    --out results/my_counts.npz
```

`--sessions 32` uses only the first 32 sessions of each set, `--no-bler` skips the channel decoding. The test
sessions are simulated on the fly and are the same in every run.

## Test sets

`2dmrs` and `1dmrs` stand for 2 DMRS symbols (OFDM symbols 2 and 11) and 1 DMRS symbol (OFDM symbol 2) per
slot. The channel parameters are those of [simulation.md](simulation.md#parameters) unless stated
otherwise.

| name | sessions | content |
|---|---|---|
| `2dmrs`, `1dmrs` | 384 | the standard distribution: 1–120 km/h, 18.5–33.5 dB |
| `*-snr10.5` … `*-snr40.5` | 128 | one SNR for all sessions, in steps of 2 dB |
| `*-speed30`, `60`, `120`, `180`, `250` | 384 | one speed for all sessions [km/h]; training covers 1–120 km/h |
| `*-speeds` | 400 | 3, 30, 120, 250 or 400 km/h at 28.5 dB; for the analysis of the states |
| `*-tdle` | 256 | TDL-E, a line-of-sight channel that is not in the training data |
| `*-delay600` | 256 | delay spread 300–600 ns; training covers 30–300 ns |
| `1dmrs-128slots` | 96 | 128 slots per session; training uses 32 |

They are defined in [`testsets.py`](../statefulnrx/testsets.py).

## Metrics

**BER.** Bit error rate of hard decisions on the LLRs, before channel decoding.

**BLER.** Each slot is one transport block, coded with the 5G NR LDPC code at rate 0.9 and decoded with 20
iterations of belief propagation. A slot with more than 8,448 information bits is split into equal code
blocks, and it fails if any of them does. BLER is the fraction of failed slots.

The simulated bits are random and not code words. The LLRs are therefore mapped to those of the all-zero
code word by flipping the sign wherever the transmitted bit was 1. For a symmetric channel, the decoder fails
equally often on every code word.

**BER gain.** BER of DeepRx divided by BER of StatefulNRX. A value above 1 means that StatefulNRX makes fewer
errors. It is computed for each training seed and then averaged over the three seeds. The 95 % interval comes
from resampling the test sessions; both receivers see the same resampled sessions.

**Reference.** All comparisons are with the DeepRx that was trained on the same data for the same number of
updates ([training.md](training.md#stages)).

## Classical references

| name | channel estimation from the pilots of the slot |
|---|---|
| `lmmse` | Linear minimum mean-square error (LMMSE) filter over frequency. It assumes paths spread evenly over the cyclic prefix, and interpolates linearly between two DMRS symbols. With one DMRS symbol, the estimate is held over the slot. |
| `genie-lmmse` | Joint LMMSE filter over time and frequency with the **true** delay profile and Doppler shift of the session. It does not know the channel itself. |

Both are followed by maximum-ratio combining over the 4 antennas and exact demapping. They use pilots only,
whereas the neural receivers also learn about the channel from the data symbols. With one DMRS symbol, this
is why even the genie falls behind the neural receivers.

## Reproducing the paper

```bash
bash scripts/evaluate_all.sh         # about 1 hour on an RTX A5000; writes results/
python scripts/make_tables.py        # the tables of docs/results.md
python scripts/make_figures.py       # the result figures in assets/
```

The repository already contains the counts in `results/`, so that the tables and figures can be made without a
GPU.

| paper | test sets | file |
|---|---|---|
| BER gains (abstract, Sec. I) | `2dmrs`, `1dmrs` | `results/main.npz` |
| Fig. 4 (BLER against SNR) | `*-snr*` | `results/snr.npz` |
| Fig. 5 (what the states hold) | `1dmrs-speeds`, `1dmrs` | `results/states.json` |
| Fig. 6 (UE speed) | `*-speed30` … `*-speed250` | `results/speed.npz` |
| other conditions | `*-tdle`, `*-delay600`, `1dmrs-128slots` | `results/other_conditions.npz` |

**Agreement with the paper's own runs.** On `2dmrs` and `1dmrs`, the bit errors and the block errors of all six
receivers agree with the research code in every single slot (RTX A5000, PyTorch 2.9.1, Sionna 2.0.1). Other
versions round differently: with PyTorch 2.16.0 and Sionna 2.2.1, the number of bit errors in eight sessions
changed by less than 0.1 %. The genie LMMSE receiver differs from the research code in the fifth digit of the BER,
because that code rounded the delay spread.

## Output files

`--out file.npz` holds the errors of every slot, so that any average can be computed later (`N` sessions, `L`
slots):

| key | shape | content |
|---|---|---|
| `<set>/<receiver>/bit_errors` | `[N, L]` | wrong bits |
| `<set>/<receiver>/block_errors` | `[N, L]` | True if the slot failed after decoding |
| `<set>/bits` | `[N]` | data bits per slot |
| `<set>/snr_db` | `[N, L]` | measured SNR of the slot |
| `<set>/speed_kmh` | `[N]` | UE speed |

[`metrics.py`](../statefulnrx/metrics.py) computes BER, BLER, gains and intervals from these files:

```python
import numpy as np
from statefulnrx.metrics import ber, ber_gain, ber_gain_interval

counts = np.load("results/main.npz")
print(ber(counts, "1dmrs", "statefulnrx_s0"))
print(ber_gain(counts, "1dmrs"), ber_gain_interval(counts, "1dmrs"))
```

## Evaluating your own receiver

A receiver is a function from a batch and its features to LLRs `[B, L, 6, 14, 144]`, positive if the bit is 1:

```python
from statefulnrx.evaluate import evaluate
from statefulnrx.metrics import ber
from statefulnrx.testsets import test_set

def my_receiver(batch, features):
    return my_model(features.x)          # features.x: [B, L, 22, 14, 144]

counts = evaluate(test_set("1dmrs"), {"mine": my_receiver})
print(ber(counts, "1dmrs", "mine"))
```
