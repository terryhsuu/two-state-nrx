"""StatefulNRX: DeepRx with an internal state that is kept and updated with every slot.

For slot t the receiver

1. **predicts** the channel of the slot from the fast state (``predict``),
2. **detects** the slot with DeepRx, which gets the prediction as extra input channels and is
   conditioned by the slow state (``detect``),
3. **updates** the fast state from the received signal and the LLRs (``update``) and the slow
   state from the network's features.

The equations are in docs/architecture.md; the comments here use the same symbols.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features import noise_channel
from .deeprx import DeepRx, output_head


@dataclass
class ReceiverState:
    """What the receiver keeps from one slot to the next: 1,577 numbers per user."""

    #: Fast state: estimate of the channel at the end of the slot, real then imaginary parts, and
    #: the log of its error variance, common to the antennas.
    channel: torch.Tensor          # [B, 2 R, K]
    log_variance: torch.Tensor     # [B, K]
    #: Slow state: mean of the network's slot-averaged features over the slots seen so far.
    feature_mean: torch.Tensor     # [B, width]
    num_slots: torch.Tensor        # [B]

    def detach(self) -> "ReceiverState":
        return ReceiverState(self.channel.detach(), self.log_variance.detach(),
                             self.feature_mean.detach(), self.num_slots.detach())


def qam_constellation(bits_per_symbol: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Points ``[M]`` and bit labels ``[M, q]`` of the unit-energy QAM of 3GPP TS 38.211."""
    q, m = bits_per_symbol, torch.arange(2 ** bits_per_symbol)
    bits = torch.stack([(m >> (q - 1 - i)) & 1 for i in range(q)], dim=1)
    sign = 1 - 2 * bits
    # Per axis (even bits: I, odd bits: Q), e.g. 64-QAM: s0 (4 - s2 (2 - s4)).
    axes = []
    for first in (0, 1):
        level = sign[:, q - 2 + first].clone()
        for i in range(q // 2 - 2, -1, -1):
            level = sign[:, 2 * i + first] * (2 ** (q // 2 - 1 - i) - level)
        axes.append(level.float())
    points = torch.complex(*axes)
    return points / points.abs().square().mean().sqrt(), bits.float()


class StatefulNRX(DeepRx):
    #: The update pools the last 4 OFDM symbols and 7 subcarriers (3 on either side).
    WINDOW_SYMBOLS = 4
    WINDOW_SUBCARRIERS = 7
    #: The slow state averages the output of this block, the one with the widest dilation.
    STATISTICS_BLOCK = 4

    def __init__(self, bits_per_symbol: int = 6, num_rx: int = 4, width: int = 280,
                 num_symbols: int = 14, num_subcarriers: int = 144, statistics_dim: int = 64,
                 prior_dropout: float = 0.1):
        """:param prior_dropout: probability of detecting a slot without a prediction in training,
            so that the network also learns to work without one."""
        super().__init__(bits_per_symbol, num_rx, width, extra_inputs=2 * num_rx + 1)
        self.num_symbols, self.num_subcarriers = num_symbols, num_subcarriers
        self.prior_dropout = prior_dropout

        # Floor of the state's error variance, started at -25 dB.
        self.floor_head = output_head(width, 1)
        nn.init.constant_(self.floor_head[-1].bias, math.log(10 ** -2.5))
        # Running mean of the features -> estimate theta of the session's statistics.
        self.statistics_mlp = nn.Sequential(nn.Linear(width, 128), nn.ReLU(inplace=True),
                                            nn.Linear(128, statistics_dim))
        # theta -> FiLM parameters of every block, through 8 shared dimensions. Zero: no effect.
        self.film_in = nn.Linear(statistics_dim, 8)
        self.film = nn.ModuleList([nn.Linear(8, 2 * width) for _ in self.blocks])
        for layer in self.film:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        # theta and the number of slots since the last update -> prediction coefficients a,
        # started at 0.9 for every OFDM symbol.
        self.prediction_mlp = nn.Sequential(nn.Linear(statistics_dim + 1, 32),
                                            nn.ReLU(inplace=True), nn.Linear(32, num_symbols))
        nn.init.zeros_(self.prediction_mlp[-1].weight)
        nn.init.constant_(self.prediction_mlp[-1].bias, math.atanh(0.9))
        # Training only: theta -> log10(speed), delay spread and SNR of the session.
        self.statistics_readout = nn.Linear(statistics_dim, 3)

        points, labels = qam_constellation(bits_per_symbol)
        self.register_buffer("qam_points", points, persistent=False)
        self.register_buffer("qam_labels", labels, persistent=False)

    def init_state(self, batch_size: int, device=None) -> ReceiverState:
        """The empty state before the first slot of a session."""
        return ReceiverState(
            channel=torch.zeros(batch_size, 2 * self.num_rx, self.num_subcarriers, device=device),
            log_variance=torch.zeros(batch_size, self.num_subcarriers, device=device),
            feature_mean=torch.zeros(batch_size, self.width, device=device),
            num_slots=torch.zeros(batch_size, device=device))

    def forward(self, x: torch.Tensor, state: Optional[ReceiverState] = None,
                return_aux: bool = False):
        """Process W consecutive slots of B users.

        :param x: ``[B, W, C, S, K]``, see :mod:`statefulnrx.features`.
        :param state: the state after the previous slot, or None at the start of a session.
        :return: LLRs ``[B, W, q, S, K]`` (positive: the bit is 1) and the new state; with
            ``return_aux`` also a dict of what the receiver estimated in every slot.
        """
        if state is None:
            state = self.init_state(x.shape[0], x.device)
        llrs, aux = [], {k: [] for k in ("prior", "prior_log_variance", "posterior",
                                         "posterior_log_variance", "coefficients", "statistics")}
        for t in range(x.shape[1]):
            xt = x[:, t]
            noise = torch.pow(10.0, 4.0 * xt[:, noise_channel(self.num_rx), 0, 0].float())
            # y has unit power and the symbols too, so the channel has power c = 1 - noise.
            power = (1.0 - noise).clamp(0.02, 1.0)
            theta = self.statistics_mlp(state.feature_mean).float()

            prior, prior_logvar, a = self.predict(state, theta, power)
            llr, features, pooled = self.detect(xt, prior, prior_logvar, theta)
            channel, logvar = self.update(xt, llr.detach(), features.detach(), noise, power)

            n = state.num_slots + 1.0
            mean = state.feature_mean + (pooled - state.feature_mean) / n[:, None]
            state = ReceiverState(channel, logvar, mean, n)
            llrs.append(llr)
            if return_aux:
                values = (prior, prior_logvar, channel, logvar, a, theta)
                for k, v in zip(aux, values, strict=True):
                    aux[k].append(v)
        llr = torch.stack(llrs, 1)
        if return_aux:
            return llr, state, {k: torch.stack(v, 1) for k, v in aux.items()}
        return llr, state

    def predict(self, state: ReceiverState, theta: torch.Tensor, power: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prior of every RE of the slot, as a Kalman filter predicts a first-order process:

            H[s, k] = a[s] H'[k],    P[s, k] = a[s]^2 P'[k] + (1 - a[s]^2) c.

        Without a state the prior is H = 0 and P = c: only the power of the channel is known.

        :return: H ``[B, 2 R, S, K]``, log P ``[B, S, K]`` and a ``[B, S]``.
        """
        B = theta.shape[0]
        slots_since_update = torch.ones(B, 1, device=theta.device)      # always 1 in this work
        a = torch.tanh(self.prediction_mlp(torch.cat([theta, slots_since_update], 1)).float())
        known = state.num_slots > 0
        if self.training and self.prior_dropout > 0:
            known = known & (torch.rand(B, device=theta.device) >= self.prior_dropout)
        h = torch.where(known[:, None, None], state.channel, torch.zeros_like(state.channel))
        p = torch.where(known[:, None], torch.exp(state.log_variance),
                        power[:, None].expand_as(state.log_variance))
        prior = a[:, None, :, None] * h[:, :, None, :]
        remaining = (a * a)[:, :, None] * p[:, None, :]
        variance = remaining + (1.0 - a * a)[:, :, None] * power[:, None, None]
        return prior, torch.log(variance.clamp_min(1e-6)), a

    def detect(self, x: torch.Tensor, prior: torch.Tensor, prior_log_variance: torch.Tensor,
               theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """DeepRx with the prior as 2 R + 1 more input channels and every block conditioned by
        theta. Returns the LLRs, the features of the last block and the slot average for the slow
        state."""
        f = self.stem(torch.cat([x, prior, prior_log_variance.unsqueeze(1)], 1))
        code = self.film_in(theta)
        for i, (block, film) in enumerate(zip(self.blocks, self.film, strict=True)):
            f = block(f, film(code).chunk(2, dim=-1))
            if i == self.STATISTICS_BLOCK:
                pooled = f.detach().float().mean(dim=(2, 3))
        return self.llr_head(f), f, pooled

    def soft_symbols(self, llr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mean and variance of the QAM symbol of each RE, given its LLRs ``[B, q, T, K]``."""
        log_p = torch.einsum("bqtk,mq->bmtk", llr, self.qam_labels)
        p = torch.softmax(log_p, dim=1)
        mean = torch.einsum("bmtk,m->btk", p.to(self.qam_points.dtype), self.qam_points)
        energy = torch.einsum("bmtk,m->btk", p, self.qam_points.abs() ** 2)
        return mean, (energy - mean.abs() ** 2).clamp_min(0.0)

    def update(self, x: torch.Tensor, llr: torch.Tensor, features: torch.Tensor,
               noise: torch.Tensor, power: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """New fast state: the channel at the end of the slot, from the slot's own signal.

        The detected symbols serve as pilots. An RE with soft symbol m and symbol variance v
        observes the channel as y / m with error variance (c v + noise) / |m|^2; for a pilot, v = 0.
        The estimate is the mean of the observations in a window around each subcarrier, weighted
        by their inverse error variances. The sum of the weights gives the variance due to noise and
        symbol uncertainty, to which the network adds a floor for all other errors.

        :return: H ``[B, 2 R, K]`` and log P ``[B, K]``.
        """
        R, T = self.num_rx, self.WINDOW_SYMBOLS
        floor = self.floor_head(features[:, :, -1:]).float()[:, 0, 0]
        with torch.autocast(device_type=x.device.type, enabled=False):
            x, llr = x[:, :, -T:].float(), llr[:, :, -T:].float()
            y = torch.complex(x[:, :R], x[:, R:2 * R])
            pilot_ls = torch.complex(x[:, 2 * R:3 * R], x[:, 3 * R:4 * R])
            is_pilot, is_data = x[:, 4 * R] > 0.5, x[:, 4 * R + 1] > 0.5
            mean, var = self.soft_symbols(llr)
            noise, power = noise.view(-1, 1, 1), power.view(-1, 1, 1)
            zero = torch.zeros_like(var)
            precision = torch.where(is_data, 1.0 / (power * var + noise), zero)
            pilot_weight = torch.where(is_pilot, (1.0 / noise).expand_as(var), zero)

            weight = (mean.abs() ** 2 * precision + pilot_weight).sum(1)
            weighted = (y * (mean.conj() * precision).unsqueeze(1)
                        + pilot_ls * pilot_weight.unsqueeze(1)).sum(2)
            weight = self._window_sum(weight).clamp_min(1e-9)
            h = torch.complex(self._window_sum(weighted.real),
                              self._window_sum(weighted.imag)) / weight[:, None]
            channel = torch.cat([h.real, h.imag], 1)
        log_variance = torch.logaddexp(-torch.log(weight), floor).clamp(-14.0, 2.0)
        return channel, log_variance

    def _window_sum(self, t: torch.Tensor) -> torch.Tensor:
        """Sum over the subcarriers of the window; subcarriers outside the band count as zero."""
        n = self.WINDOW_SUBCARRIERS
        mean = F.avg_pool1d(t.reshape(-1, 1, t.shape[-1]), n, stride=1, padding=n // 2,
                            count_include_pad=True)
        return (mean * n).reshape(t.shape)
