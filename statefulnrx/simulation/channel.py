"""Time-varying channel of a session.

One session is one continuous realisation of a TDL channel: the path gains evolve over all of its
slots and are never redrawn at a slot boundary. This is the temporal correlation that a state
can use. The channel acts on the time-domain waveform, so inter-carrier interference (from the
change of the channel within an OFDM symbol) is part of the received signal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
from sionna.phy.channel import cir_to_ofdm_channel, one_ring_corr_mat, subcarrier_frequencies
from sionna.phy.channel.tr38901 import TDL

from .config import ChannelConfig, LinkConfig
from .rng import SessionRNG

SPEED_OF_LIGHT = 299_792_458.0


@dataclass(frozen=True)
class ChannelParameters:
    """Channel statistics of one session."""

    tdl_model: str
    delay_spread_ns: float
    speed_kmh: float
    doppler_hz: float
    angle_of_arrival_deg: float
    angular_spread_deg: float


def draw_channel_parameters(cfg: ChannelConfig, link: LinkConfig,
                            rng: SessionRNG) -> ChannelParameters:
    model = rng.choice(cfg.tdl_models, cfg.tdl_weights)
    delay_spread = rng.uniform(*cfg.delay_spread_ns)
    if cfg.speed_grid_kmh is not None:
        speed = float(rng.choice(cfg.speed_grid_kmh))
    else:
        speed = rng.log_uniform(*cfg.speed_kmh)
    angle = rng.uniform(*cfg.angle_of_arrival_deg)
    spread = rng.uniform(*cfg.angular_spread_deg)
    return ChannelParameters(
        tdl_model=model, delay_spread_ns=delay_spread, speed_kmh=speed,
        doppler_hz=speed / 3.6 * link.carrier_frequency / SPEED_OF_LIGHT,
        angle_of_arrival_deg=angle, angular_spread_deg=spread)


class SessionChannel:
    def __init__(self, cfg: ChannelConfig, link: LinkConfig, num_slots: int, l_min: int,
                 l_max: int, device: str):
        self.cfg, self.link, self.num_slots, self.device = cfg, link, num_slots, device
        self.l_min, self.l_max = l_min, l_max
        self.num_samples = num_slots * link.samples_per_slot

    def sample(self, params: ChannelParameters,
               rng: SessionRNG) -> Tuple[torch.Tensor, torch.Tensor]:
        """Path gains ``[1, 1, R, 1, 1, P, T]`` on the snapshot grid and delays ``[1, 1, 1, P]``.

        The gains are normalised to unit average power per receive antenna over the session.
        """
        correlation = one_ring_corr_mat(
            torch.tensor(params.angle_of_arrival_deg, dtype=torch.float32, device=self.device),
            self.link.num_rx, d_h=self.cfg.antenna_spacing,
            sigma_phi_deg=params.angular_spread_deg, device=self.device)
        speed = params.speed_kmh / 3.6
        tdl = TDL(model=params.tdl_model, delay_spread=params.delay_spread_ns * 1e-9,
                  carrier_frequency=self.link.carrier_frequency, min_speed=speed, max_speed=speed,
                  num_rx_ant=self.link.num_rx, num_tx_ant=1, rx_corr_mat=correlation,
                  num_sinusoids=self.cfg.num_sinusoids,
                  # Doppler shift of the line-of-sight path. The default depends on the version.
                  los_angle_of_arrival=math.pi / 4, device=self.device)
        # Draw the fading from this session's generator, so that it depends on the session only.
        tdl.torch_rng.set_state(rng.torch.get_state())
        snapshots = math.ceil(self.num_samples / self.cfg.snapshot_stride) + 2
        gains, delays = tdl(1, snapshots, self.link.sampling_frequency / self.cfg.snapshot_stride)
        rng.torch.set_state(tdl.torch_rng.get_state())
        power = (gains.abs() ** 2).sum(dim=5, keepdim=True).mean(dim=(2, 6), keepdim=True)
        return gains / torch.sqrt(power.clamp_min(1e-20)), delays

    def _interpolate(self, gains: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
        """Path gains at the given sample indices, linear between snapshots."""
        t = samples / self.cfg.snapshot_stride
        i = torch.clamp(t.floor().to(torch.int64), 0, gains.shape[-1] - 2)
        frac = (t - i.to(t.dtype)).to(gains.real.dtype)
        g0, g1 = gains.index_select(-1, i), gains.index_select(-1, i + 1)
        return g0 + (g1 - g0) * frac

    def taps(self, gains: torch.Tensor, delays: torch.Tensor) -> torch.Tensor:
        """Discrete-time channel ``[1, 1, R, 1, 1, T, l_max - l_min + 1]``, one set of taps per
        sample: the path gains convolved with the sinc pulse of the band-limited system."""
        n = torch.arange(self.num_samples, device=self.device, dtype=torch.float32)
        g = self._interpolate(gains, n)
        lag = torch.arange(self.l_min, self.l_max + 1, device=self.device, dtype=delays.dtype)
        tau = delays.unsqueeze(2).unsqueeze(4).unsqueeze(-1)
        pulse = torch.sinc(lag.view(1, 1, 1, 1, 1, 1, -1) - tau * self.link.sampling_frequency)
        pulse = pulse.to(g.dtype).expand(*g.shape[:5], *pulse.shape[5:])
        return torch.einsum("...pt,...pl->...tl", g, pulse)

    def frequency_response(self, gains: torch.Tensor, delays: torch.Tensor) -> torch.Tensor:
        """Channel of every RE, ``[L, S, K, R]``, at the middle of each OFDM symbol."""
        centres, position = [], 0
        for cp in self.link.cp_lengths(self.num_slots):
            position += cp
            centres.append(position + self.link.fft_size / 2.0)
            position += self.link.fft_size
        g = self._interpolate(gains, torch.tensor(centres, device=self.device,
                                                  dtype=torch.float32))
        freqs = subcarrier_frequencies(self.link.fft_size, self.link.subcarrier_spacing,
                                       device=self.device)
        h = cir_to_ofdm_channel(freqs, g, delays, normalize=False)[0, 0, :, 0, 0]
        first, K = self.link.first_subcarrier, self.link.num_subcarriers
        h = h[..., first:first + K].reshape(self.link.num_rx, self.num_slots,
                                            self.link.num_symbols, K)
        return h.permute(1, 2, 3, 0).contiguous()


def apply_channel(x: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """``y[n] = sum_l taps[n, l] x[n - l]``: ``[1, 1, 1, T]`` to ``[1, 1, R, T]``."""
    num_taps = taps.shape[-1]
    padded = torch.cat([x.new_zeros(*x.shape[:-1], num_taps - 1), x], dim=-1)
    delayed = torch.flip(padded.unfold(-1, num_taps, 1), dims=[-1])     # x[n], x[n - 1], ...
    return (taps * delayed.unsqueeze(1).unsqueeze(1)).sum(-1).sum(4).sum(3)
