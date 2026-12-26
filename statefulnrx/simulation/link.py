"""Resource grid, pilots and OFDM modulation.

A session is modulated as one waveform of ``num_slots * samples_per_slot`` samples, so the channel
runs through all of its slots without a break.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sionna.phy.channel import time_lag_discrete_time_channel
from sionna.phy.mapping import Constellation, Mapper
from sionna.phy.ofdm import OFDMDemodulator, OFDMModulator

from .config import LinkConfig

#: With ``comb_offsets="varying"``, the pilots of this many consecutive slots together form a
#: uniform comb.
OFFSET_PERIOD_SLOTS = 4


@dataclass
class Pilots:
    """Pilot layout of one session. L: slots, S: OFDM symbols, K: subcarriers."""

    mask: torch.Tensor           # [L, S, K] bool, REs that carry a pilot
    data_mask: torch.Tensor      # [L, S, K] bool, REs that carry data (all others)
    values: torch.Tensor         # [L, S, K] complex64, transmitted pilots, 0 elsewhere


def _pilot_sequence(length: int, root: int, rng: np.random.Generator) -> np.ndarray:
    """Zadoff-Chu sequence: constant modulus, a different one per session.

    A stand-in for the pseudo-random QPSK sequence of NR DMRS. The receivers only need the pilots
    to be known, of constant modulus and different between users.
    """
    while np.gcd(root, length) != 1:
        root = int(rng.integers(1, length))
    n = np.arange(length)
    return np.exp(-1j * np.pi * root * n * (n + length % 2) / length).astype(np.complex64)


def make_pilots(link: LinkConfig, num_slots: int, num_dmrs_symbols: int, comb: int, offset: str,
                rng: np.random.Generator, device: str) -> Pilots:
    S, K = link.num_symbols, link.num_subcarriers
    if K % comb:
        raise ValueError(f"comb {comb} does not divide {K} subcarriers")
    symbols = link.dmrs_positions[num_dmrs_symbols]
    root = int(rng.integers(1, K))
    n_pilots = K // comb
    sequence = torch.from_numpy(_pilot_sequence(n_pilots, root, rng)).to(device)

    mask = torch.zeros(num_slots, S, K, dtype=torch.bool, device=device)
    values = torch.zeros(num_slots, S, K, dtype=torch.complex64, device=device)
    shift_per_slot = max(1, comb // OFFSET_PERIOD_SLOTS) if offset == "varying" else 0
    for slot in range(num_slots):
        first = (comb // 2 + slot * shift_per_slot) % comb
        subcarriers = torch.arange(first, K, comb, device=device)
        for j, s in enumerate(symbols):
            mask[slot, s, subcarriers] = True
            # A cyclic shift per DMRS symbol, so that no two of them are identical.
            values[slot, s, subcarriers] = torch.roll(sequence, (2 * slot + j) % n_pilots)
    return Pilots(mask=mask, data_mask=~mask, values=values)


class OFDMLink:
    """Bits to waveform and waveform to received resource grid, for sessions of fixed length."""

    def __init__(self, link: LinkConfig, num_slots: int, bits_per_symbol: int, device: str):
        self.cfg, self.num_slots, self.bits_per_symbol = link, num_slots, bits_per_symbol
        self.device = device
        cp = torch.tensor(link.cp_lengths(num_slots), dtype=torch.int32, device=device)
        # Taps of the discrete-time channel. l_min < 0: the sinc pulse starts before the path does,
        # and the demodulator shifts its FFT window accordingly.
        self.l_min, self.l_max = time_lag_discrete_time_channel(link.sampling_frequency,
                                                                link.max_delay)
        self.modulator = OFDMModulator(cyclic_prefix_length=cp, device=device)
        self.demodulator = OFDMDemodulator(fft_size=link.fft_size, l_min=self.l_min,
                                           cyclic_prefix_length=cp, device=device)
        constellation = Constellation("qam", bits_per_symbol, normalize=True, device=device)
        self.mapper = Mapper(constellation=constellation, device=device)
        first = link.first_subcarrier
        self.subcarriers = torch.arange(first, first + link.num_subcarriers, device=device)

    @property
    def num_samples(self) -> int:
        return self.num_slots * self.cfg.samples_per_slot

    def draw_bits(self, pilots: Pilots, generator: torch.Generator) -> torch.Tensor:
        """``[L, bits per slot]`` uint8. Every slot of a session has the same number of data REs."""
        n = int(pilots.data_mask[0].sum()) * self.bits_per_symbol
        return torch.stack([torch.randint(0, 2, (n,), generator=generator, device=self.device,
                                          dtype=torch.uint8) for _ in range(self.num_slots)])

    def modulate(self, bits: torch.Tensor, pilots: Pilots) -> torch.Tensor:
        """Waveform ``[1, 1, 1, T]``. The bits fill the data REs of a slot symbol by symbol,
        within an OFDM symbol by increasing subcarrier."""
        grid = pilots.values.clone()
        for slot in range(self.num_slots):
            qam = self.mapper(bits[slot].reshape(1, -1).to(torch.float32)).reshape(-1)
            grid[slot][pilots.data_mask[slot]] = qam
        S = self.cfg.num_symbols
        full = torch.zeros(self.num_slots * S, self.cfg.fft_size, dtype=grid.dtype,
                           device=self.device)
        full[:, self.subcarriers] = grid.reshape(self.num_slots * S, -1)
        return self.modulator(full.reshape(1, 1, 1, self.num_slots * S, self.cfg.fft_size))

    def demodulate(self, waveform: torch.Tensor) -> torch.Tensor:
        """``[1, 1, R, T]`` to the received grid ``[L, S, K, R]``."""
        y = self.demodulator(waveform)[0, 0][..., self.subcarriers]        # [R, L * S, K]
        y = y.reshape(y.shape[0], self.num_slots, self.cfg.num_symbols, -1)
        return y.permute(1, 2, 3, 0).contiguous()
