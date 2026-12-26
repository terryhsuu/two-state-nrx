# Results

All neural receivers are trained with three seeds. Unless stated otherwise, a number is the mean over
the seeds, and the conditions are those of [simulation.md](simulation.md#parameters): 64-QAM, 1–120 km/h,
18.5–33.5 dB, code rate 0.9. DeepRx is trained on the same data for the same number of updates.
**BER gain** is the BER of DeepRx divided by that of StatefulNRX, with a 95 % interval over the test sessions.
[evaluation.md](evaluation.md) explains the metrics and the test sets.

`python scripts/make_tables.py` prints the tables from the counts in `results/`.

- [Main results](#main-results)
- [Block error rate against SNR](#block-error-rate-against-snr)
- [UE speed](#ue-speed)
- [Other conditions](#other-conditions)
- [What the fast state contains](#what-the-fast-state-contains)
- [What the slow state contains](#what-the-slow-state-contains)


## Main results

384 sessions of 32 slots, with one DMRS symbol per slot (OFDM symbol 2) and with two (OFDM symbols 2 and 11).
The SNR at a given BLER is read from the curves of the next section.

|  | 1 DMRS, DeepRx | 1 DMRS, StatefulNRX | 2 DMRS, DeepRx | 2 DMRS, StatefulNRX |
| --- | --- | --- | --- | --- |
| BER [10⁻³] | 1.97 | 1.71 | 1.50 | 1.44 |
| BLER | 2.70 % | 2.27 % | 1.85 % | 1.76 % |
| SNR for 10% BLER | 20.00 dB | 19.85 dB | 19.72 dB | 19.66 dB |
| SNR for 1% BLER | 24.94 dB | 24.43 dB | 24.13 dB | 24.09 dB |

|  | BER gain [95 %] | per seed |
| --- | --- | --- |
| 1 DMRS symbol | 1.15 [1.12, 1.19] | 1.12 / 1.11 / 1.22 |
| 2 DMRS symbols | 1.04 [1.04, 1.05] | 1.04 / 1.04 / 1.05 |

With two DMRS symbols, the pilots show the channel near the beginning and near the end of every slot, and the
state adds little. With one DMRS symbol, the receiver must follow the channel from OFDM symbol 2 to the end of the
slot on its own. Here the state replaces much of the missing pilot: at 1 % BLER, dropping the second DMRS symbol
costs DeepRx 0.81 dB, but StatefulNRX only 0.34 dB.

The gain comes from what the states contain, not from the added layers. In slot 0, where both states are empty,
StatefulNRX makes 10 % more bit errors than DeepRx with one DMRS symbol and 3 % more with two.

## Block error rate against SNR

![Block error rate against SNR](../assets/bler.png)

128 sessions per SNR, i.e. 12,288 slots per point for the neural receivers (three seeds) and 4,096 for the LMMSE
receivers. Grey areas are outside the SNR range of the training. Values of 0 mean that no slot failed; they are not
drawn. A value of 0.0002 corresponds to only two or three failed slots.

**One DMRS symbol**

| SNR | DeepRx | StatefulNRX | LMMSE | genie LMMSE |
| --- | --- | --- | --- | --- |
| 10.5 dB | 1 | 1 | 1 | 1 |
| 12.5 dB | 0.96 | 0.96 | 0.98 | 0.96 |
| 14.5 dB | 0.78 | 0.77 | 0.91 | 0.75 |
| 16.5 dB | 0.41 | 0.4 | 0.62 | 0.48 |
| 18.5 dB | 0.19 | 0.18 | 0.4 | 0.34 |
| 20.5 dB | 0.081 | 0.076 | 0.3 | 0.28 |
| 22.5 dB | 0.032 | 0.028 | 0.26 | 0.25 |
| 24.5 dB | 0.012 | 0.0096 | 0.25 | 0.25 |
| 26.5 dB | 0.0053 | 0.0033 | 0.25 | 0.24 |
| 28.5 dB | 0.0034 | 0.002 | 0.25 | 0.25 |
| 30.5 dB | 0.0023 | 0.00098 | 0.25 | 0.25 |
| 32.5 dB | 0.0019 | 0.00057 | 0.25 | 0.25 |
| 34.5 dB | 0.0018 | 0.00041 | 0.25 | 0.25 |
| 36.5 dB | 0.0017 | 0.00041 | 0.25 | 0.25 |
| 38.5 dB | 0.0017 | 0.00033 | 0.26 | 0.26 |
| 40.5 dB | 0.0019 | 0.00033 | 0.26 | 0.26 |

**Two DMRS symbols**

| SNR | DeepRx | StatefulNRX | LMMSE | genie LMMSE |
| --- | --- | --- | --- | --- |
| 10.5 dB | 1 | 1 | 1 | 0.99 |
| 12.5 dB | 0.96 | 0.96 | 0.97 | 0.93 |
| 14.5 dB | 0.76 | 0.76 | 0.84 | 0.61 |
| 16.5 dB | 0.39 | 0.38 | 0.47 | 0.3 |
| 18.5 dB | 0.17 | 0.17 | 0.19 | 0.12 |
| 20.5 dB | 0.07 | 0.068 | 0.082 | 0.05 |
| 22.5 dB | 0.025 | 0.024 | 0.038 | 0.017 |
| 24.5 dB | 0.0081 | 0.008 | 0.018 | 0.0056 |
| 26.5 dB | 0.002 | 0.002 | 0.0098 | 0.00098 |
| 28.5 dB | 0.00081 | 0.00081 | 0.0088 | 0 |
| 30.5 dB | 0.00041 | 0.00024 | 0.0081 | 0 |
| 32.5 dB | 0 | 0 | 0.0083 | 0 |
| 34.5 dB | 0 | 0 | 0.0095 | 0 |
| 36.5 dB | 0 | 0 | 0.01 | 0 |
| 38.5 dB | 0 | 0 | 0.01 | 0 |
| 40.5 dB | 0 | 0 | 0.011 | 0 |

With one DMRS symbol, both LMMSE receivers stay at a BLER of 0.25. They use pilots only and cannot know how the
channel changes after OFDM symbol 2, even with perfect statistics. The neural receivers also use the received data
symbols. From 32.5 to 40.5 dB, 110 of 61,440 slots fail with DeepRx, and 25 with StatefulNRX.

## UE speed

<p align="center"><img src="../assets/speed.png" width="55%" alt="BER gain against UE speed"></p>

The same 384 sessions at different speeds. Training covers 1–120 km/h.

**One DMRS symbol**

|  | BER [10⁻³], DeepRx | BER [10⁻³], StatefulNRX | BER gain [95 %] | per seed | BLER, DeepRx | BLER, StatefulNRX |
| --- | --- | --- | --- | --- | --- | --- |
| 30 km/h | 2.63 | 2.51 | 1.05 [1.04, 1.05] | 1.04 / 1.03 / 1.07 | 4.45 % | 4.27 % |
| 60 km/h | 3.64 | 3.26 | 1.11 [1.10, 1.13] | 1.08 / 1.07 / 1.18 | 6.36 % | 5.60 % |
| 120 km/h | 9.29 | 6.26 | 1.47 [1.43, 1.51] | 1.40 / 1.33 / 1.69 | 17.93 % | 11.78 % |
| 180 km/h | 26.34 | 14.08 | 1.86 [1.80, 1.91] | 1.79 / 1.65 / 2.13 | 50.50 % | 29.99 % |
| 250 km/h | 71.50 | 37.53 | 1.90 [1.84, 1.97] | 1.91 / 1.74 / 2.05 | 87.66 % | 74.50 % |

**Two DMRS symbols**

|  | BER [10⁻³], DeepRx | BER [10⁻³], StatefulNRX | BER gain [95 %] | per seed | BLER, DeepRx | BLER, StatefulNRX |
| --- | --- | --- | --- | --- | --- | --- |
| 30 km/h | 2.32 | 2.26 | 1.02 [1.02, 1.03] | 1.02 / 1.02 / 1.03 | 4.00 % | 3.90 % |
| 60 km/h | 2.69 | 2.60 | 1.03 [1.03, 1.04] | 1.03 / 1.03 / 1.04 | 4.61 % | 4.48 % |
| 120 km/h | 4.08 | 3.78 | 1.08 [1.07, 1.09] | 1.07 / 1.07 / 1.10 | 7.13 % | 6.51 % |
| 180 km/h | 7.48 | 6.69 | 1.12 [1.11, 1.12] | 1.10 / 1.10 / 1.15 | 15.96 % | 14.08 % |
| 250 km/h | 15.95 | 14.34 | 1.11 [1.11, 1.12] | 1.09 / 1.09 / 1.15 | 45.67 % | 40.47 % |

At 250 km/h, the channel decorrelates within one slot. Our explanation of the gain is that the state still describes
the beginning of the slot: together with the pilots on OFDM symbol 2, it shows the network how the channel moves. The
absolute error rates are high at this speed. With one DMRS symbol, 75 % of the slots fail at code rate 0.9.

## Other conditions

None of these conditions occurs in training: a line-of-sight channel with another delay profile (TDL-E), delay spreads
of 300–600 ns instead of 30–300 ns, and sessions of 128 slots instead of 32.

|  | BER [10⁻³], DeepRx | BER [10⁻³], StatefulNRX | BER gain [95 %] | per seed | BLER, DeepRx | BLER, StatefulNRX |
| --- | --- | --- | --- | --- | --- | --- |
| TDL-E, 1 DMRS | 0.46 | 0.35 | 1.30 [1.21, 1.40] | 1.23 / 1.18 / 1.48 | 0.19 % | 0.14 % |
| TDL-E, 2 DMRS | 0.28 | 0.26 | 1.08 [1.07, 1.11] | 1.08 / 1.09 / 1.09 | 0.06 % | 0.06 % |
| 300–600 ns, 1 DMRS | 8.51 | 7.89 | 1.08 [1.07, 1.09] | 1.07 / 1.06 / 1.10 | 19.98 % | 18.42 % |
| 300–600 ns, 2 DMRS | 7.03 | 6.78 | 1.04 [1.03, 1.04] | 1.03 / 1.03 / 1.05 | 16.52 % | 15.77 % |
| 128 slots, 1 DMRS | 2.23 | 2.09 | 1.07 [1.05, 1.10] | 1.05 / 1.05 / 1.10 | 3.76 % | 3.44 % |

## What the fast state contains

![What the two states contain](../assets/states.png)

The fast state is a channel estimate and can be compared with the true channel of the simulation. The table gives
its normalised mean squared error (NMSE) at the end of the slot, and the error of the prediction that is made from it
for the next slot (one DMRS symbol, 28.5 dB). The *limit* is the error of the best linear prediction from a perfect
estimate, $`1 - J_0^2(2\pi f_D\tau_s)`$ (Jakes' model). The last two columns compare the learned coefficient of the last
OFDM symbol with its theoretical optimum $`J_0(2\pi f_D\tau_{13})`$.

| speed | state [dB] | prediction, symbols 0 / 6 / 13 [dB] | limit, symbols 0 / 6 / 13 [dB] | $`a_{13}`$ | best $`a_{13}`$ |
| --- | --- | --- | --- | --- | --- |
| 3 km/h | -30.7 | -30.6 / -29.5 / -27.2 | -48.3 / -37.6 / -32.4 | 0.99 | 1.00 |
| 30 km/h | -28.3 | -26.0 / -17.3 / -12.1 | -28.3 / -17.7 / -12.5 | 0.95 | 0.97 |
| 120 km/h | -18.5 | -15.0 / -5.7 / -1.4 | -16.3 / -6.0 / -1.9 | 0.82 | 0.59 |
| 250 km/h | -7.2 | -5.4 / 0.9 / 3.1 | -10.0 / -1.2 / -0.2 | 0.76 | -0.19 |

- At 30 and 120 km/h, the prediction is within 0.7 dB of the limit from OFDM symbol 3 on. At 3 km/h, the error of the
  state itself dominates.
- At 120 km/h, the predicted channel is useful at the beginning of the next slot and hardly at its end.
- The coefficients follow the speed in the right direction, but too weakly: at 120 km/h, $`a_{13}`$ is 0.82 instead of
  0.59. For a perfect state, this costs 0.3 dB. At 250 km/h, outside the training range, the prediction for the second
  half of the slot is worse than none (NMSE above 0 dB). The network copes with this, because the prediction
  is only one of its inputs.

## What the slow state contains

The table gives the fraction of the variance across the 384 test sessions ($`R^2`$) that a linear readout of the slow
state explains, by cross-validation (one DMRS symbol).

|  | SNR | delay spread | speed |
| --- | --- | --- | --- |
| after 1 slot | 0.98 | 0.41 | 0.04 |
| after 8 slots | 0.99 | 0.48 | 0.40 |
| after 31 slots | 0.99 | 0.53 | 0.74 |

The SNR is an input of the receiver and is available at once. The Doppler spread, which is given here by the speed,
cannot be seen in a single slot. It emerges over the session, which is the purpose of the slow state.
