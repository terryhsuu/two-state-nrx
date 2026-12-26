# Training

- [Quick start](#quick-start)
- [Stages](#stages)
- [Loss](#loss)
- [Optimisation](#optimisation)
- [What a seed is](#what-a-seed-is)
- [Logs](#logs)
- [Reproducibility](#reproducibility)
- [Training your own variant](#training-your-own-variant)

## Quick start

```bash
bash scripts/train_all.sh 0          # all stages of seed 0, about 8 hours on an RTX A5000
```

This trains StatefulNRX and the DeepRx that it is compared with. The checkpoints are written to
`runs/seed0/`. To evaluate them:

```bash
python -m statefulnrx.evaluate --receivers runs/seed0/statefulnrx.pt runs/seed0/deeprx.pt
```

Training needs about 20 GB of GPU memory. A single stage runs with, for example,

```bash
python -m statefulnrx.train statefulnrx --seed 0 --dir runs/seed0
```

It starts from the checkpoint of the previous stage in the same directory, or from the one given
with `--init`.

## Stages

64-QAM receivers do not train reliably from random weights. The training therefore goes from 16-QAM to
64-QAM, and the state is added last:

| stage | receiver | modulation | starts from | peak learning rate | sessions | time |
|---|---|---|---|---|---|---|
| `deeprx-16qam` | DeepRx | 16-QAM | random weights | 8 × 10⁻⁴ | 0–39,999 | 1.5 h |
| `deeprx-16qam-2` | DeepRx | 16-QAM | `deeprx-16qam` | 3 × 10⁻⁴ | 40,000–79,999 | 1.5 h |
| `deeprx-64qam` | DeepRx | 64-QAM | `deeprx-16qam-2` | 8 × 10⁻⁴ | 0–39,999 | 1.5 h |
| `statefulnrx` | **StatefulNRX** | 64-QAM | `deeprx-64qam` | 3 × 10⁻⁴ | 40,000–79,999 | 1.7 h |
| `deeprx` | **DeepRx** (reference) | 64-QAM | `deeprx-64qam` | 3 × 10⁻⁴ | 40,000–79,999 | 1.5 h |

The last two stages start from the same weights and see the same sessions in the same order with the same
schedule. The difference between the two receivers is therefore due to the state, not to more training.

When a stage starts from a receiver with fewer inputs or outputs, the new weights are zero, so that the
training continues from exactly the same function
([architecture.md](architecture.md#starting-from-a-trained-deeprx)).

The sessions are simulated during training, in a background thread, and never reused. See
[simulation.md](simulation.md#parameters) for their distribution.

## Loss

For the DeepRx reference, the loss is the binary cross-entropy of the LLRs, averaged over the transmitted
bits. StatefulNRX adds three terms:

| term | weight | purpose |
|---|---|---|
| Negative log-likelihood of the true channel under the posterior $`(\hat{\mathbf H}_{t\mid t}, P_{t\mid t})`$ | 0.1 | trains the floor, so that $`P`$ is a true error variance |
| The same under the prior $`(\hat{\mathbf H}_{t\mid t-1}, P_{t\mid t-1})`$, on all REs | 0.1 | trains the coefficients $`a_s`$ |
| Squared error of a linear readout of $`\hat\theta`$: speed (log), delay spread and SNR of the session | 0.1 | makes the slow state encode the statistics of the channel |

For an estimate $`\hat{\mathbf H}`$ with variance $`P`$, the negative log-likelihood is
$`|\mathbf H - \hat{\mathbf H}|^2 / P + \log P`$. It is smallest if the estimate is accurate *and* $`P`$ equals its
squared error. It can be negative, and so can the total loss.

The true channel and the statistics of the session are known in a simulation. They are used in the loss
only, never as an input.

> **Auxiliary loss of the first three stages.** They add the squared error of a channel estimate read from the
> DeepRx features (weight 0.3, reduced to 0 over the first half of the stage). Its target lacks the unknown
> phase of the session, so the network can hardly learn it, and we do not expect an effect on the result. It is
> kept so that this code repeats the training of the paper.

## Optimisation

- **Truncated back-propagation through time.** A session has 32 slots. The weights are updated after every
  8 slots, 4 times per batch. The state goes on to the next 8 slots, but no gradient flows back across
  this boundary. DeepRx is updated equally often.
- **Size.** 2,500 batches of 16 sessions per stage: 40,000 sessions, 1.28 million slots and 10,000 updates.
- **AdamW** with weight decay 10⁻⁴ and a one-cycle schedule: the learning rate rises to its peak within the
  first 5 % of the batches and then falls to almost 0.
- **Gradient clipping** at a norm of 0.5, separately for the detector and for the layers that estimate the
  state.
- **No prior in 10 % of the slots**, chosen at random per user, in addition to the first slot of every
  session. The receiver learns to work without a state.
- **Mixed precision** (bfloat16). The evaluation uses 32-bit floats.

## What a seed is

One seed is one complete, independent training. It sets the initial weights and selects the training
sessions; the sessions of different seeds do not overlap. The test sessions are the same for all seeds. All
results are given for three seeds.

## Logs

Each stage writes `<stage>.jsonl` with one record per 100 batches (averages over these batches):

| key | meaning |
|---|---|
| `ber` | bit error rate on the training sessions |
| `bit_loss` | binary cross-entropy per bit |
| `posterior_nll`, `prior_nll`, `statistics_mse` | additional terms of StatefulNRX |
| `skipped_windows` | updates skipped because of a non-finite gradient; should stay 0 |

Values to expect at the end of each stage (seed 0): `ber` 0.044, 0.043, 0.0024, 0.0020 (StatefulNRX) and 0.0022
(DeepRx). The 16-QAM stages have a higher BER because they are trained at a lower SNR. In the first stage the
BER stays near 0.38 for some 300 batches before it falls.

## Reproducibility

On one machine, repeated runs give identical weights. We also compared this code with the research code
that produced the paper's checkpoints: after 12 batches (48 updates), the weights of the stages `deeprx-16qam`
and `statefulnrx` agree in every bit (RTX A5000, PyTorch 2.9.1, Sionna 2.0.1). Other GPUs or library versions
will give slightly different receivers.

## Training your own variant

- Other data: edit `training_config` in [`train.py`](../statefulnrx/train.py), or the defaults in
  [`simulation/config.py`](../statefulnrx/simulation/config.py).
- Another schedule or starting point: add an entry to `STAGES`.
- A short test run: `python -m statefulnrx.train statefulnrx --init checkpoints/deeprx_s0.pt --dir runs/test
  --batches 100`.
