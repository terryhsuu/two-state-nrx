"""Random numbers of a session.

Session ``i`` of a split depends only on (seed, split, i): it is the same whatever was generated
before it and whatever the batch size. The splits use disjoint seeds, so training and test
sessions never coincide.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

_SPLIT_STRIDE = 1 << 40


def session_seed(seed: int, split: str, index: int) -> int:
    digest = hashlib.sha256(split.encode("utf-8")).digest()
    split_offset = (int.from_bytes(digest[:8], "big") % 4096) * _SPLIT_STRIDE
    return ((seed & 0xFFFFFFFF) * (1 << 44) + split_offset + index) % (1 << 63)


@dataclass
class SessionRNG:
    """``np`` draws the parameters of a session, ``torch`` its bits, fading and noise."""

    np: np.random.Generator
    torch: torch.Generator
    device: str

    @classmethod
    def create(cls, seed: int, split: str, index: int, device: str) -> "SessionRNG":
        s = session_seed(seed, split, index)
        gen = torch.Generator(device=device)
        gen.manual_seed(s)
        return cls(np=np.random.default_rng(s), torch=gen, device=device)

    def uniform(self, low: float, high: float) -> float:
        return float(self.np.uniform(low, high))

    def log_uniform(self, low: float, high: float) -> float:
        return float(np.exp(self.np.uniform(np.log(low), np.log(high))))

    def choice(self, options: Sequence, weights: Optional[Sequence[float]] = None):
        p = None
        if weights is not None:
            p = np.asarray(weights, dtype=np.float64)
            p = p / p.sum()
        return options[int(self.np.choice(len(options), p=p))]

    def skip(self, n: int) -> None:
        """Discard ``n`` parameter draws (see ``session._skip_unused_draws``)."""
        self.np.random(n)
