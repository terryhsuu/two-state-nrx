"""From a batch of sessions to the input and the targets of the receivers.

Shapes: B sessions, L slots, S = 14 OFDM symbols, K = 144 subcarriers, R = 4 receive antennas,
q bits per QAM symbol. Complex quantities are split into real parts, then imaginary parts.

The input has 4 R + 6 = 22 channels per resource element (RE):

====== ====================================================================================
0-7    received signal y, real part of the 4 antennas, then imaginary part
8-15   least-squares channel estimate y / pilot on the pilot REs, zero elsewhere
16     1 on pilot REs
17     1 on data REs
18     log10(noise variance) / 4
19-21  one-hot modulation order (QPSK, 16-QAM, 64-QAM); two channels for a 16-QAM receiver
====== ====================================================================================
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:                  # the receivers work without the simulation (and Sionna)
    from .simulation import SessionBatch


def num_input_channels(num_rx: int, bits_per_symbol: int) -> int:
    return 4 * num_rx + 3 + bits_per_symbol // 2


def noise_channel(num_rx: int) -> int:
    """Index of the input channel that holds log10(noise variance) / 4."""
    return 4 * num_rx + 2


@dataclass
class Features:
    x: torch.Tensor           # [B, L, C, S, K] input of the receivers
    bits: torch.Tensor        # [B, L, q, S, K] transmitted bits, 0 where there is no data
    data_mask: torch.Tensor   # [B, L, S, K] bool
    #: Channel that multiplies the transmitted symbols in ``y``: the training target and the
    #: reference for the receiver's channel state. Not an input of any receiver.
    channel: torch.Tensor     # [B, L, 2 R, S, K]
    #: The same without the session's unknown phase and path loss. Used only by the auxiliary loss
    #: of the DeepRx training stages (see docs/training.md).
    channel_without_phase: torch.Tensor


def noise_variance(batch: SessionBatch) -> torch.Tensor:
    """``[B]`` noise variance per RE, in the scale of ``batch.y``."""
    power = torch.tensor([s["noise_power"] for s in batch.info])
    scale = torch.tensor([s["scale"] for s in batch.info])
    return (power / scale.pow(2)).to(batch.y.device)


def least_squares(y: torch.Tensor, pilots: torch.Tensor, pilot_mask: torch.Tensor) -> torch.Tensor:
    """``y / pilot`` on the pilot REs and zero elsewhere, ``[..., S, K, R]``."""
    p = pilots.unsqueeze(-1)
    return y * p.conj() / (p.abs() ** 2).clamp_min(1e-6) * pilot_mask.unsqueeze(-1)


def bits_to_grid(bits: torch.Tensor, data_mask: torch.Tensor, bits_per_symbol: int) -> torch.Tensor:
    """Place the bits of each slot on the REs that carry them: ``[B, L, n]`` to ``[B, L, q, S, K]``.

    The j-th data RE of a slot, counted along the subcarriers of one OFDM symbol after the other,
    carries bits ``q j, ..., q j + q - 1``.
    """
    B, L, S, K = data_mask.shape
    mask = data_mask.reshape(B * L, S * K)
    rank = (mask.cumsum(1) - 1).clamp_min(0)
    index = rank.unsqueeze(-1) * bits_per_symbol + torch.arange(bits_per_symbol, device=bits.device)
    grid = bits.reshape(B * L, -1).to(torch.float32).gather(1, index.reshape(B * L, -1))
    grid = grid.reshape(B * L, S * K, bits_per_symbol) * mask.unsqueeze(-1)
    return grid.reshape(B, L, S, K, bits_per_symbol).permute(0, 1, 4, 2, 3).contiguous()


def to_real(t: torch.Tensor) -> torch.Tensor:
    """Complex ``[B, L, S, K, R]`` to real ``[B, L, 2 R, S, K]``."""
    return torch.cat([t.real, t.imag], dim=-1).permute(0, 1, 4, 2, 3)


def to_complex(t: torch.Tensor, dim: int = 2) -> torch.Tensor:
    """Inverse of the split: the first half of ``dim`` is the real part."""
    re, im = t.chunk(2, dim=dim)
    return torch.complex(re, im)


def make_features(batch: SessionBatch, bits_per_symbol: Optional[int] = None) -> Features:
    q = batch.info[0]["bits_per_symbol"]
    if bits_per_symbol is not None and bits_per_symbol != q:
        raise ValueError(f"the receiver expects {bits_per_symbol} bits per symbol, "
                         f"the sessions have {q}")
    B, L, S, K, R = batch.y.shape
    device = batch.y.device

    def constant(value: torch.Tensor) -> torch.Tensor:
        return value.reshape(B, 1, 1, 1, 1).expand(B, L, 1, S, K)

    noise = torch.log10(noise_variance(batch).clamp_min(1e-12)) / 4.0
    order = [torch.full((B,), float(m == q), device=device) for m in range(2, q + 1, 2)]
    x = torch.cat([
        to_real(batch.y), to_real(least_squares(batch.y, batch.pilots, batch.pilot_mask)),
        batch.pilot_mask.float().unsqueeze(2), batch.data_mask.float().unsqueeze(2),
        constant(noise), *map(constant, order)], dim=2)

    scale = torch.tensor([s["scale"] for s in batch.info], device=device)
    gain = torch.tensor([s["slot_gain"] for s in batch.info], device=device)
    phase = torch.tensor([s["phase"] for s in batch.info], device=device)
    factor = torch.polar(gain / scale.reshape(B, 1), phase.reshape(B, 1).expand(B, L))
    return Features(
        x=x, bits=bits_to_grid(batch.bits, batch.data_mask, q), data_mask=batch.data_mask,
        channel=to_real(batch.h * factor.reshape(B, L, 1, 1, 1)),
        channel_without_phase=to_real(batch.h / scale.reshape(B, 1, 1, 1, 1)))
