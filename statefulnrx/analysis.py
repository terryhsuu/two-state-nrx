"""What the two states of StatefulNRX hold, compared with the true channel of the simulation."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np
import torch
from scipy.special import j0

from .features import make_features
from .models import StatefulNRX
from .simulation import LinkConfig
from .testsets import TestSet

_LINK = LinkConfig()
SYMBOL_DURATION = _LINK.slot_duration / _LINK.num_symbols
STATISTICS = ("log10_speed", "delay_spread", "snr")


def jakes_correlation(speed_kmh: float) -> np.ndarray:
    """Correlation of the channel at the time of the fast state with the channel at each OFDM
    symbol of the next slot, ``[S]``.

    The state averages the last 4 symbols of a slot. Their centre lies s + 2.5 symbols before
    symbol s of the next slot.
    """
    doppler = speed_kmh / 3.6 * _LINK.carrier_frequency / 299_792_458.0
    lag = (np.arange(_LINK.num_symbols) + 2.5) * SYMBOL_DURATION
    return j0(2 * math.pi * doppler * lag)


def _squared_error(estimate: torch.Tensor, channel: torch.Tensor) -> torch.Tensor:
    """Squared error per complex entry; real and imaginary parts are stacked on dim 2."""
    re, im = ((estimate - channel) ** 2).chunk(2, dim=2)
    return re + im


@torch.no_grad()
def fast_state_error(model: StatefulNRX, test_set: TestSet, batch_size: int = 16,
                     device: str = "cuda:0") -> Dict[int, Dict[str, object]]:
    """Normalised mean squared error (NMSE) of the channel estimates, by speed.

    ``prior_nmse``: of the prediction for each OFDM symbol of slots 1, 2, ...;
    ``state_nmse``: of the state itself, at the last symbol of every slot;
    ``coefficients``: the mean of a[s].
    """
    generator = test_set.generator(device)
    sums = defaultdict(lambda: defaultdict(float))
    for first in range(0, test_set.num_sessions, batch_size):
        batch = generator.batch(range(first, min(first + batch_size, test_set.num_sessions)))
        features = make_features(batch, model.bits_per_symbol)
        _, _, aux = model(features.x, return_aux=True)
        h = features.channel
        power = _squared_error(torch.zeros_like(h), h)                    # [B, L, R, S, K]
        prior = _squared_error(aux["prior"].float(), h)
        state = _squared_error(aux["posterior"].float(), h[..., -1, :])
        for b, info in enumerate(batch.info):
            s = sums[round(info["speed_kmh"])]
            s["prior"] += prior[b, 1:].sum(dim=(0, 1, 3)).double()
            s["prior_power"] += power[b, 1:].sum(dim=(0, 1, 3)).double()
            s["state"] += state[b].sum().double()
            s["state_power"] += power[b, ..., -1, :].sum().double()
            s["coefficients"] += aux["coefficients"][b, 1:].mean(0).double()
            s["sessions"] += 1
    return {v: {"prior_nmse": (s["prior"] / s["prior_power"]).tolist(),
                "state_nmse": float(s["state"] / s["state_power"]),
                "coefficients": (s["coefficients"] / s["sessions"]).tolist()}
            for v, s in sorted(sums.items())}


def _ridge(x: np.ndarray, y: np.ndarray, strength: float):
    mean, std = x.mean(0), x.std(0) + 1e-6

    def design(z):
        return np.hstack([(z - mean) / std, np.ones((len(z), 1))])

    a = design(x)
    penalty = strength * np.diag(np.r_[np.ones(x.shape[1]), 0.0])
    weights = np.linalg.solve(a.T @ a + penalty, a.T @ y)
    return lambda z: design(z) @ weights


def linear_probe_r2(x: np.ndarray, y: np.ndarray, seed: int = 0,
                    strengths: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)) -> float:
    """Fraction of the variance of ``y`` that a linear (ridge) readout of ``x`` explains, by 5-fold
    cross-validation. The strength of the ridge is chosen within each training part."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(y))
    rng.shuffle(order)
    prediction = np.zeros_like(y)
    for test in np.array_split(order, 5):
        train = np.setdiff1d(order, test)
        shuffled = train.copy()
        rng.shuffle(shuffled)
        inner = [(np.setdiff1d(train, v), np.sort(v)) for v in np.array_split(shuffled, 4)]
        errors = [sum(((_ridge(x[t], y[t], c)(x[v]) - y[v]) ** 2).sum() for t, v in inner)
                  for c in strengths]
        best = strengths[int(np.argmin(errors))]
        test = np.sort(test)
        prediction[test] = _ridge(x[train], y[train], best)(x[test])
    return 1.0 - float(((prediction - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


@torch.no_grad()
def slow_state_content(model: StatefulNRX, test_set: TestSet, batch_size: int = 16,
                       device: str = "cuda:0") -> Dict[str, List[float]]:
    """How well a linear probe reads the session's statistics from the slow state (R^2) after 1,
    2, ... slots."""
    generator = test_set.generator(device)
    theta, targets = [], []
    for first in range(0, test_set.num_sessions, batch_size):
        batch = generator.batch(range(first, min(first + batch_size, test_set.num_sessions)))
        _, _, aux = model(make_features(batch, model.bits_per_symbol).x, return_aux=True)
        theta.append(aux["statistics"].double().cpu().numpy())
        targets += [(math.log10(s["speed_kmh"]), s["delay_spread_ns"], s["snr_db"])
                    for s in batch.info]
    theta, targets = np.concatenate(theta), np.asarray(targets)
    # The statistics used in slot t are those of the t slots before it.
    return {name: [linear_probe_r2(theta[:, t], targets[:, i]) for t in range(1, theta.shape[1])]
            for i, name in enumerate(STATISTICS)}
