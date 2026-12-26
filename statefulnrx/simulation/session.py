"""Sessions: one user, one continuous channel, ``num_slots`` consecutive slots."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch

from .channel import SessionChannel, apply_channel, draw_channel_parameters
from .config import SNR_RE_OFFSET_DB, SimulationConfig
from .link import OFDMLink, make_pilots
from .rng import SessionRNG

#: Sinusoids that make up the path-loss drift of a session.
_DRIFT_COMPONENTS = 2


@dataclass
class Session:
    """One session. L: slots, S: OFDM symbols, K: subcarriers, R: receive antennas.

    On every RE, ``y = h * gain * x + noise``, with the QAM symbol or pilot ``x`` and one complex
    ``gain`` per slot. ``y`` is scaled to unit average power over the session, with one factor for
    all of its slots, so the changes of the channel from slot to slot remain visible.
    """

    y: torch.Tensor                      # [L, S, K, R] complex64, received grid
    bits: torch.Tensor                   # [L, bits per slot] uint8
    pilot_mask: torch.Tensor             # [L, S, K] bool
    data_mask: torch.Tensor              # [L, S, K] bool
    pilots: torch.Tensor                 # [L, S, K] complex64
    snr_db: torch.Tensor                 # [L] float32, measured SNR per RE of each slot
    h: torch.Tensor                      # [L, S, K, R] complex64, channel of unit average power
    y_noiseless: Optional[torch.Tensor]  # as y, without the noise
    info: Dict[str, Any]                 # the session's parameters


def _skip_unused_draws(rng: SessionRNG) -> Dict[str, float]:
    """Keep the sessions identical to those of the paper.

    The paper's data come from a larger simulator that draws more parameters per session than
    this one needs. Skipping as many random numbers here makes session ``i`` of this package
    the same as session ``i`` of the paper. Only the two values that are returned are used.
    """
    rng.skip(22)
    rng.skip({0: 3, 1: 6, 2: 20}[rng.choice((0, 1, 2), (0.3, 0.4, 0.3))])
    rng.skip(1)
    phase = rng.uniform(-math.pi, math.pi)
    rng.skip(25)
    drift = rng.uniform(0.0, 1.0)
    rng.skip(3)
    return {"phase": phase, "drift": drift}


class SessionGenerator:
    """Generates sessions of one distribution. ``generate(i)`` always returns the same session."""

    def __init__(self, cfg: SimulationConfig, split: str = "train",
                 store_noiseless: bool = False):
        self.cfg, self.split, self.store_noiseless = cfg, split, store_noiseless
        self.link = OFDMLink(cfg.link, cfg.num_slots, cfg.bits_per_symbol, cfg.device)
        self.channel = SessionChannel(cfg.channel, cfg.link, cfg.num_slots, self.link.l_min,
                                      self.link.l_max, cfg.device)

    def _path_loss_gain(self, drift_db: float, rng: SessionRNG) -> torch.Tensor:
        """Smooth gain over the session, ``[T]``, with a peak-to-peak range of ``drift_db``."""
        T, fs, dev = self.link.num_samples, self.cfg.link.sampling_frequency, self.cfg.device
        waves = [(rng.uniform(0.5, 3.0), rng.uniform(0.0, 2 * math.pi))
                 for _ in range(_DRIFT_COMPONENTS)]
        if drift_db <= 0.0:
            return torch.ones(T, device=dev)
        t = torch.arange(T, device=dev, dtype=torch.float32) / fs
        g = torch.zeros(T, device=dev)
        for period, phase in waves:                      # periods in units of the session length
            g = g + torch.sin(2 * math.pi * t / (period * (T / fs)) + phase)
        g = g / _DRIFT_COMPONENTS
        g_db = (g - g.mean()) / (g.max() - g.min()).clamp_min(1e-6) * drift_db
        return 10 ** (g_db / 20.0)

    @torch.no_grad()
    def generate(self, index: int) -> Session:
        cfg, link, L = self.cfg, self.cfg.link, self.cfg.num_slots
        rng = SessionRNG.create(cfg.seed, self.split, index, cfg.device)

        # Parameters of the session. The order of the draws defines the sessions: do not change it.
        ch = draw_channel_parameters(cfg.channel, link, rng)
        extra = _skip_unused_draws(rng)
        low, high = cfg.channel.path_loss_drift_db
        drift_db = low + (high - low) * extra["drift"]
        p = cfg.pilots
        rng.choice((cfg.bits_per_symbol,))
        num_dmrs = int(rng.choice(p.num_dmrs_symbols, p.num_dmrs_weights))
        comb = int(rng.choice(p.comb_sizes, p.comb_weights))
        offset = str(rng.choice(p.comb_offsets, p.comb_offset_weights))
        snr_time_db = rng.uniform(cfg.snr_db[0] - SNR_RE_OFFSET_DB,
                                  cfg.snr_db[1] - SNR_RE_OFFSET_DB)
        pilots = make_pilots(link, L, num_dmrs, comb, offset, rng.np, cfg.device)

        # Transmitted waveform, channel and path loss.
        bits = self.link.draw_bits(pilots, rng.torch)
        x = self.link.modulate(bits, pilots)
        gains, delays = self.channel.sample(ch, rng)
        y = apply_channel(x, self.channel.taps(gains, delays))
        path_loss = self._path_loss_gain(drift_db, rng)
        y = y * path_loss.to(y.dtype)
        slot_gain = path_loss.reshape(L, -1).mean(dim=1)

        # Noise, relative to the average received power of the session.
        noise_power = ((y.abs() ** 2).mean() / 10 ** (snr_time_db / 10.0)).clamp_min(1e-30)
        slot_power = (y.abs() ** 2).reshape(link.num_rx, L, -1).mean(dim=(0, 2))
        slot_snr_db = 10.0 * torch.log10(slot_power / noise_power) + SNR_RE_OFFSET_DB
        noiseless = y.clone() if self.store_noiseless else None
        noise = torch.complex(
            torch.randn(y.shape, generator=rng.torch, device=cfg.device),
            torch.randn(y.shape, generator=rng.torch, device=cfg.device))
        y = y + noise * torch.sqrt(noise_power / 2.0).to(torch.complex64)

        # Unknown phase of the receiver's oscillator, constant over the session.
        phase = torch.full((y.shape[-1],), extra["phase"], dtype=torch.float32, device=cfg.device)
        rotation = torch.exp(1j * phase.to(torch.complex64))
        grid = self.link.demodulate(y * rotation)
        scale = float(torch.sqrt((grid.abs() ** 2).mean()).clamp_min(1e-20))
        if noiseless is not None:
            noiseless = self.link.demodulate(noiseless * rotation) / scale

        info = {
            "index": index, "split": self.split, "bits_per_symbol": cfg.bits_per_symbol,
            "num_dmrs_symbols": num_dmrs, "comb": comb, "comb_offset": offset,
            "snr_db": snr_time_db + SNR_RE_OFFSET_DB, "path_loss_drift_db": drift_db,
            "noise_power": float(noise_power), "scale": scale, "phase": extra["phase"],
            "slot_gain": [float(g) for g in slot_gain.cpu()], **vars(ch),
        }
        return Session(y=grid / scale, bits=bits, pilot_mask=pilots.mask,
                       data_mask=pilots.data_mask, pilots=pilots.values,
                       snr_db=slot_snr_db.to(torch.float32),
                       h=self.channel.frequency_response(gains, delays),
                       y_noiseless=noiseless, info=info)

    def batch(self, indices: Sequence[int]) -> "SessionBatch":
        return SessionBatch.collate([self.generate(int(i)) for i in indices])


@dataclass
class SessionBatch:
    """B sessions of one distribution; the fields of :class:`Session` with a leading axis B."""

    y: torch.Tensor                      # [B, L, S, K, R]
    bits: torch.Tensor                   # [B, L, max bits per slot], padded with zeros
    pilot_mask: torch.Tensor             # [B, L, S, K]
    data_mask: torch.Tensor              # [B, L, S, K]
    pilots: torch.Tensor                 # [B, L, S, K]
    snr_db: torch.Tensor                 # [B, L]
    h: torch.Tensor                      # [B, L, S, K, R]
    y_noiseless: Optional[torch.Tensor]
    info: List[Dict[str, Any]]

    @classmethod
    def collate(cls, sessions: Sequence[Session]) -> "SessionBatch":
        # Sessions with fewer pilots carry more bits.
        n = max(s.bits.shape[-1] for s in sessions)
        bits = [torch.nn.functional.pad(s.bits, (0, n - s.bits.shape[-1])) for s in sessions]
        stack = {k: torch.stack([getattr(s, k) for s in sessions])
                 for k in ("y", "pilot_mask", "data_mask", "pilots", "snr_db", "h")}
        noiseless = (None if sessions[0].y_noiseless is None
                     else torch.stack([s.y_noiseless for s in sessions]))
        return cls(bits=torch.stack(bits), y_noiseless=noiseless,
                   info=[s.info for s in sessions], **stack)
