# Architecture

This page explains what StatefulNRX computes, tensor by tensor, and why it is built this way.
The code is in [`statefulnrx/models/statefulnrx.py`](../statefulnrx/models/statefulnrx.py) and
[`statefulnrx/models/deeprx.py`](../statefulnrx/models/deeprx.py).

![Block diagram of StatefulNRX](../assets/architecture.png)

- [Setting and notation](#setting-and-notation)
- [Input](#input)
- [Step 1: predict the channel](#step-1-predict-the-channel)
- [Step 2: detect the slot](#step-2-detect-the-slot)
- [Step 3: update the fast state](#step-3-update-the-fast-state)
- [Step 4: update the slow state](#step-4-update-the-slow-state)
- [The state](#the-state)
- [Starting from a trained DeepRx](#starting-from-a-trained-deeprx)
- [Design choices](#design-choices)
- [Cost](#cost)

## Setting and notation

One user transmits one layer from one antenna to a base station with $`R = 4`$ antennas. A slot has
$`S = 14`$ OFDM symbols and $`K = 144`$ subcarriers. On the resource element (RE) of symbol $`s`$ and
subcarrier $`k`$, the base station receives

```math
\mathbf{y}[s,k] = \mathbf{h}[s,k]\,x[s,k] + \mathbf{n}[s,k] \in \mathbb{C}^4 ,
```

where $`x`$ is a 64-QAM symbol or a known pilot (DMRS). The channel $`\mathbf{h}`$ changes over time
and frequency, and it is strongly correlated from one slot to the next.

A per-slot receiver such as DeepRx maps the input $`X_t`$ of slot $`t`$ to the log-likelihood ratios
(LLRs) $`\ell_t`$ of its bits. A stateful receiver also uses and returns a state:

```math
(\ell_t, S_t) = f(X_t, S_{t-1}).
```

A subscript $`t \mid t-1`$ marks a prediction for slot $`t`$ from the slots before it (the *prior*), and
$`t \mid t`$ an estimate that also uses slot $`t`$ itself (the *posterior*).

Tensor shapes below are for $`B`$ users and one slot. The code has one more axis for the slots,
`[B, W, ...]`, and processes them one after the other. Complex numbers are stored as real parts
followed by imaginary parts, so the channel at 4 antennas takes 8 real channels.

## Input

`x`: `[B, 22, 14, 144]`, made by [`make_features`](../statefulnrx/features.py).

| channels | content |
|---|---|
| 0–7 | received signal $`\mathbf{y}`$ |
| 8–15 | least-squares channel estimate $`\mathbf{y}/x`$ on the pilot REs, 0 elsewhere |
| 16, 17 | masks of the pilot REs and of the data REs |
| 18 | $`\log_{10}(\sigma^2)/4`$, with the noise variance $`\sigma^2`$ per RE |
| 19–21 | one-hot modulation order (QPSK, 16-QAM, 64-QAM) |

The received signal of a session is scaled to unit average power, with one factor for all slots. The
average power of the channel per RE is therefore $`c = 1 - \sigma^2`$.

DeepRx sees exactly the same 22 channels.

## Step 1: predict the channel

`predict`: the fast state `[B, 8, 144]`, `[B, 144]` and $`\hat\theta_{t-1}`$ `[B, 64]` → prior
`[B, 8, 14, 144]` and its log-variance `[B, 14, 144]`

The fast state is an estimate $`\hat{\mathbf H}_{t-1\mid t-1}[k]`$ of the channel at the end of the
previous slot, with its error variance $`P_{t-1\mid t-1}[k]`$. It is moved to each OFDM symbol $`s`$ of the
current slot as a Kalman filter would do for a first-order process:

```math
\hat{\mathbf H}_{t\mid t-1}[s,k] = a_s\,\hat{\mathbf H}_{t-1\mid t-1}[k], \qquad
P_{t\mid t-1}[s,k] = a_s^2\,P_{t-1\mid t-1}[k] + (1-a_s^2)\,c .
```

The coefficient $`a_s`$ says how similar the channel at symbol $`s`$ still is to the state. With
$`a_s = 1`$ nothing has changed. With $`a_s = 0`$ the state is worthless, and only the average power $`c`$ of
the channel is known. For a channel with Doppler shift $`f_D`$ and rich scattering (Jakes' model), the
best value is $`J_0(2\pi f_D \tau_s)`$, with the time $`\tau_s`$ since the state. The receiver does not know
$`f_D`$. A small network computes all 14 coefficients from the slow state:

```math
\mathbf a = \tanh\big(\mathrm{MLP}(\hat\theta_{t-1}, \Delta t)\big) \in (-1, 1)^{14}.
```

$`\Delta t`$ is the number of slots since the last update. It is always 1 in this work; the input is there
for schedules with gaps.

Before the first slot of a session nothing is known: $`\hat{\mathbf H} = \mathbf 0`$ and $`P = c`$.

## Step 2: detect the slot

`detect`: input `[B, 22, 14, 144]` and prior `[B, 9, 14, 144]` → LLRs `[B, 6, 14, 144]`

The detector is DeepRx: a 3×3 convolution to 280 channels, nine residual blocks of depthwise
separable convolutions, and a 1×1 convolution to 6 LLRs per RE. The blocks are dilated by up to 3 OFDM
symbols and 12 subcarriers. Each LLR can use all 14 symbols and 73 subcarriers on either side. Two things
are added:

- **The prior is an input.** $`\hat{\mathbf H}_{t\mid t-1}`$ (8 channels) and $`\log P_{t\mid t-1}`$ (1 channel)
  are appended to the 22 input channels. The network decides on its own how far to trust them.
- **The slow state conditions every block** by feature-wise linear modulation (FiLM). Linear layers
  map $`\hat\theta_{t-1}`$ to a gain $`\gamma`$ and a bias $`\beta`$ for each of the 280 channels. They act on the
  normalised features $`v`$ of the block: $`v \leftarrow v\,(1 + \tanh\gamma) + \beta`$.

An LLR is positive if the bit is more likely 1.

## Step 3: update the fast state

`update`: received signal, LLRs and features of the last block → posterior `[B, 8, 144]` and
log-variance `[B, 144]`

Once a slot is detected, its data symbols are approximately known and can serve as additional
pilots. The new state is computed from them by a fixed formula; only the floor in (3) is learned.

**(1) Soft symbols.** The LLRs give the probability $`p_m`$ of each of the 64 constellation points $`x_m`$.
The mean and the variance of the transmitted symbol follow for each RE:

```math
\bar x = \sum_m p_m x_m, \qquad v = \sum_m p_m |x_m|^2 - |\bar x|^2 .
```

**(2) Weighted mean of channel observations.** Each RE observes the channel as $`\mathbf y / \bar x`$.
Substituting $`x = \bar x + (x - \bar x)`$ into the signal model shows that the error of this observation has the
variance $`(c v + \sigma^2)/|\bar x|^2`$: noise, plus the uncertainty of the symbol seen through the
channel. The observations in a window $`\mathcal W_k`$ around subcarrier $`k`$ are averaged with the
inverse of these variances as weights $`w`$:

```math
w = \frac{|\bar x|^2}{c v + \sigma^2}, \qquad
W[k] = \sum_{\mathcal W_k} w, \qquad
\hat{\mathbf H}_{t\mid t}[k] = \frac{1}{W[k]} \sum_{\mathcal W_k} w\,\frac{\mathbf y}{\bar x}
 = \frac{1}{W[k]} \sum_{\mathcal W_k} \frac{\mathbf y\,\bar x^*}{c v + \sigma^2}.
```

$`\mathcal W_k`$ contains the last 4 OFDM symbols and 7 subcarriers ($`k-3`$ to $`k+3`$), 28 REs in total.
Pilots enter with $`v = 0`$. An RE whose symbol is unclear gets a small weight, and an RE about which the
receiver knows nothing gets none.

**(3) Error variance.** If the channel were constant within the window and the LLRs were exact, the
error variance would be $`1/W[k]`$. Neither holds: the channel changes within 4 symbols, and
some decisions are wrong although the LLRs are confident. The network predicts a floor $`f[k]`$ for these
errors from the features of the last OFDM symbol:

```math
P_{t\mid t}[k] = \frac{1}{W[k]} + e^{f[k]} .
```

At medium and high SNR the floor is the larger term by far.

Unlike in a Kalman filter, the prior is not averaged into the new estimate. It has already done its work
in the detection. The state therefore describes slot $`t`$ only, and an outdated estimate is gone after
one slot.

## Step 4: update the slow state

Features after block 4 `[B, 280, 14, 144]` → $`\hat\theta_t`$ `[B, 64]`

The best way to process a slot depends on statistics of the channel that hardly change within
a session, such as the Doppler spread. One slot shows them only roughly: at 10 km/h the
channel barely changes within 0.5 ms. The slow state collects the evidence. The features of block 4 are
averaged over the slot to $`\phi_t`$ `[B, 280]`, and these vectors over all slots so far:

```math
\mathbf s_t = \mathbf s_{t-1} + \frac{1}{t+1}\,(\phi_t - \mathbf s_{t-1}), \qquad
\hat\theta_t = \mathrm{MLP}(\mathbf s_t).
```

$`\hat\theta_t`$ sets the coefficients $`\mathbf a`$ of step 1 and the FiLM parameters of step 2 of the next
slot. During training, a linear readout of $`\hat\theta`$ has to predict the speed, the delay spread and the SNR
of the session, so that these quantities are encoded in it.

## The state

| part | tensor | numbers per user |
|---|---|---|
| channel estimate $`\hat{\mathbf H}_{t\mid t}`$ | `channel` `[B, 8, 144]` | 1,152 |
| its error variance (log) | `log_variance` `[B, 144]` | 144 |
| mean of the features $`\mathbf s_t`$ | `feature_mean` `[B, 280]` | 280 |
| number of slots so far | `num_slots` `[B]` | 1 |
| | | **1,577** |

This is less than one of the 280 feature maps of the network (14 × 144 = 2,016 numbers).

## Starting from a trained DeepRx

StatefulNRX is not trained from scratch. It starts from a trained DeepRx, and at that point it computes
**exactly the same LLRs** as DeepRx:

- the weights of the 9 new input channels of the first convolution are zero;
- the FiLM layers are zero, which means a gain of 1 and a bias of 0;
- the update reads the LLRs and features, but its gradients do not flow back into them.

Training then improves on a working receiver (`warm_start` in
[`train.py`](../statefulnrx/train.py), checked by `test_warm_start_keeps_the_llrs`).

## Design choices

| choice | reason |
|---|---|
| Two states | The channel itself changes within a slot and must be re-estimated quickly. Its statistics change slowly and need many slots of averaging. One update rule cannot do both. |
| The fast state is a channel estimate, not a learned code | It can be compared with the true channel in a simulation, and how it ages is known from theory. |
| The state has an error variance | The network can tell a good prediction from a poor one. |
| The prior is only an input | The network can ignore a misleading prior, for example at speeds that it was not trained for. |
| The state describes one slot only | An error cannot build up over many slots. The price: the state cannot average the noise over slots at low speed. |
| A window of 4 symbols × 7 subcarriers | The most accurate of the sizes we compared. A larger window averages more noise, but the channel changes within it. |
| Training without a prior in 10 % of the slots | The first slot of a session has none, so the network must also work without it. |

## Cost

| | parameters | GMAC per slot | state per user | run time: 1 user | 16 users |
|---|---|---|---|---|---|
| DeepRx | 1,537,494 | 3.052 | – | 2.4 ms | 16.8 ms |
| StatefulNRX | 1,653,888 | 3.097 (+1.5 %) | 1,577 numbers | 5.2 ms | 19.7 ms |

`python scripts/complexity.py --latency` prints these numbers. The operations are counted in the convolutions and
linear layers. (The paper states +1.4 %. That count includes an auxiliary output of DeepRx that is needed in training
only.) The run time is per slot on an RTX A5000 with 32-bit floats and without any optimisation. For a single user it
is dominated by the overhead of the many small operations of the update. A slot lasts 0.5 ms, so this
implementation does not run in real time.
