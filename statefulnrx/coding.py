"""Block error rate with the 5G NR LDPC code.

Each slot is one transport block of fixed code rate. The simulated bits are random, not code
words, so the decoder cannot check them directly. Flipping the sign of every LLR whose bit was 1
gives the LLRs that would have been received if the all-zero code word had been sent; for a
symmetric channel the decoder fails equally often on every code word (the usual all-zero code
word method). A block is in error if the decoder returns anything but zeros.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder

#: Longest information block of one LDPC code word (TS 38.212, base graph 1).
MAX_INFO_BITS = 8448


class SlotDecoder:
    """Decodes slots of ``num_bits`` coded bits. A slot with too many information bits for one code
    word is split into equal code blocks and fails if any of them does."""

    def __init__(self, num_bits: int, rate: float, iterations: int = 20, device: str = "cuda:0"):
        self.blocks = 1
        while round(rate * (num_bits // self.blocks)) > MAX_INFO_BITS:
            self.blocks += 1
        self.n = num_bits // self.blocks
        self.k = round(rate * self.n)
        self.decoder = LDPC5GDecoder(LDPC5GEncoder(self.k, self.n, device=device), hard_out=True,
                                     num_iter=iterations, return_infobits=True, device=device)

    @property
    def info_bits_per_slot(self) -> int:
        return self.blocks * self.k

    @torch.no_grad()
    def slot_errors(self, llr: torch.Tensor, bits: torch.Tensor, chunk: int = 64) -> torch.Tensor:
        """``[N]`` bool for LLRs and bits ``[N, num_bits]``."""
        zero_word = llr.float() * (1.0 - 2.0 * bits.float())
        words = zero_word[:, :self.blocks * self.n].reshape(-1, self.n)
        failed = [self.decoder(w).sum(-1) > 0 for w in words.split(chunk)]
        return torch.cat(failed).reshape(-1, self.blocks).any(dim=1)


_DECODERS: Dict[Tuple[int, float, str], SlotDecoder] = {}


def block_errors(llr: torch.Tensor, bits: torch.Tensor, data_mask: torch.Tensor,
                 rate: float = 0.9) -> torch.Tensor:
    """``[B, L]`` bool: which slots fail. ``llr`` and ``bits``: ``[B, L, q, S, K]``."""
    B, L = llr.shape[:2]
    mask = data_mask.unsqueeze(2).expand_as(llr)
    n = int(mask[0, 0].sum())
    if int(mask.sum()) != n * B * L:
        raise ValueError("all slots must have the same number of data REs")
    key = (n, rate, str(llr.device))
    if key not in _DECODERS:
        _DECODERS[key] = SlotDecoder(n, rate, device=key[2])
    failed = _DECODERS[key].slot_errors(llr[mask].reshape(B * L, n), bits[mask].reshape(B * L, n))
    return failed.reshape(B, L)
