"""Classical reference receivers: LMMSE channel estimation, maximum-ratio combining and exact
(APP) demapping.

Both estimators filter the least-squares estimates of the pilots of the current slot. They differ
in the channel statistics behind the filter:

* ``lmmse``: none of the session's statistics. Along frequency it assumes paths spread evenly over
  the cyclic prefix; between two DMRS symbols it interpolates linearly, and outside them (or with a
  single one) it holds the nearest estimate.
* ``genie-lmmse``: the true power-delay profile and the true Doppler shift of the session, in a
  joint filter over time and frequency. It does not know the channel itself.

Both know the noise variance, as the neural receivers do. The filters are computed once per
session, which requires the same pilot REs in every slot (true for all test sets).
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
from scipy.special import j0
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.mapping import Demapper

from .features import Features, noise_variance
from .simulation import LinkConfig, SessionBatch

_LINK = LinkConfig()


def frequency_correlation(delays: torch.Tensor, powers: torch.Tensor, k1: torch.Tensor,
                          k2: torch.Tensor) -> torch.Tensor:
    """Correlation of the channel between subcarriers, ``[len(k1), len(k2)]``."""
    dk = (k1.reshape(-1, 1) - k2.reshape(1, -1)).double()
    phase = -2.0 * math.pi * _LINK.subcarrier_spacing * dk[..., None] * delays
    return (torch.exp(1j * phase) * powers).sum(-1)


def time_correlation(s1: torch.Tensor, s2: torch.Tensor, doppler_hz: float) -> torch.Tensor:
    """Correlation of the channel between OFDM symbols (Jakes), ``[len(s1), len(s2)]``."""
    dt = (s1.reshape(-1, 1) - s2.reshape(1, -1)).double() * (_LINK.slot_duration
                                                             / _LINK.num_symbols)
    return torch.from_numpy(j0(2.0 * math.pi * doppler_hz * dt.cpu().numpy())).to(dt.device)


def lmmse_filter(target: torch.Tensor, pilots: torch.Tensor, ls: torch.Tensor,
                 noise: float) -> torch.Tensor:
    """Filter ``[T, P]`` from normalised correlations target-pilot and pilot-pilot, and the
    least-squares estimates ``[P, R]`` of the first slot, which give the power of the channel."""
    power = max(float((ls.abs() ** 2).mean()) - noise, 1e-6)
    covariance = pilots * power + noise * torch.eye(len(pilots), device=pilots.device)
    return torch.linalg.solve(covariance.mT, (target * power).mT).mT.to(torch.complex64)


def _pilot_estimates(batch: SessionBatch, b: int) -> Tuple[torch.Tensor, ...]:
    """OFDM symbols and subcarriers of the pilots, and their estimates ``[L, P, R]``."""
    mask = batch.pilot_mask[b]
    if not bool((mask == mask[0]).all()):
        raise ValueError("the LMMSE receivers need the same pilot REs in every slot")
    s, k = mask[0].nonzero(as_tuple=True)
    return s, k, batch.y[b][:, s, k] / batch.pilots[b][:, s, k].unsqueeze(-1)


def estimate_lmmse(batch: SessionBatch, b: int, noise: float) -> torch.Tensor:
    """Channel of session ``b``, ``[L, S, K, R]``."""
    L, S, K, R = batch.y[b].shape
    device = batch.y.device
    s, k, ls = _pilot_estimates(batch, b)
    symbols = s.unique(sorted=True)
    first = k[s == symbols[0]]                          # the same in every DMRS symbol
    # 64 equally strong paths, evenly spread over the cyclic prefix.
    delays = (torch.arange(64, device=device).double() + 0.5) / 64
    delays = delays * _LINK.cp_other / _LINK.sampling_frequency
    powers = torch.full_like(delays, 1.0 / 64)
    grid = torch.arange(K, device=device)
    n = len(first)
    w = lmmse_filter(frequency_correlation(delays, powers, grid, first),
                     frequency_correlation(delays, powers, first, first), ls[0, :n], noise)
    h = [torch.einsum("kp,lpr->lkr", w, ls[:, i * n:(i + 1) * n]) for i in range(len(symbols))]
    start, stop = int(symbols[0]), int(symbols[-1])
    t = torch.arange(S, device=device, dtype=torch.float32)
    alpha = ((t - start) / max(stop - start, 1)).clamp(0.0, 1.0).reshape(1, S, 1, 1)
    return h[0].unsqueeze(1) * (1 - alpha) + h[-1].unsqueeze(1) * alpha


def estimate_genie_lmmse(batch: SessionBatch, b: int, noise: float) -> torch.Tensor:
    """Channel of session ``b``, ``[L, S, K, R]``, with its true statistics."""
    L, S, K, R = batch.y[b].shape
    device, info = batch.y.device, batch.info[b]
    tdl = TDL(model=info["tdl_model"], delay_spread=info["delay_spread_ns"] * 1e-9,
              carrier_frequency=_LINK.carrier_frequency, min_speed=0.0, max_speed=0.0,
              device=str(device))
    delays, powers = tdl.delays.double(), tdl.mean_powers.double()
    powers = powers / powers.sum()
    s, k, ls = _pilot_estimates(batch, b)
    grid_s = torch.arange(S, device=device).repeat_interleave(K)
    grid_k = torch.arange(K, device=device).repeat(S)
    doppler = info["doppler_hz"]
    w = lmmse_filter(
        frequency_correlation(delays, powers, grid_k, k) * time_correlation(grid_s, s, doppler),
        frequency_correlation(delays, powers, k, k) * time_correlation(s, s, doppler),
        ls[0], noise)
    return torch.einsum("gp,lpr->lgr", w, ls).reshape(L, S, K, R)


ESTIMATORS = {"lmmse": estimate_lmmse, "genie-lmmse": estimate_genie_lmmse}


class ClassicalReceiver:
    """LMMSE channel estimation, maximum-ratio combining, demapping."""

    def __init__(self, name: str, bits_per_symbol: int = 6, device: str = "cuda:0"):
        self.estimate = ESTIMATORS[name]
        self.demapper = Demapper("app", "qam", bits_per_symbol, device=device)

    @torch.no_grad()
    def __call__(self, batch: SessionBatch, features: Features) -> torch.Tensor:
        """LLRs ``[B, L, q, S, K]``."""
        noise = noise_variance(batch)
        llr = torch.zeros_like(features.bits)
        for b in range(len(batch.info)):
            h = self.estimate(batch, b, float(noise[b]))
            energy = (h.abs() ** 2).sum(-1).clamp_min(1e-12)
            symbols = (h.conj() * batch.y[b]).sum(-1) / energy
            mask = batch.data_mask[b]
            flat = self.demapper(symbols[mask].reshape(1, -1),
                                 (noise[b] / energy)[mask].reshape(1, -1))
            out = llr.new_zeros(*mask.shape, llr.shape[2])
            out[mask] = flat.reshape(-1, llr.shape[2])
            llr[b] = out.permute(0, 3, 1, 2)
        return llr
