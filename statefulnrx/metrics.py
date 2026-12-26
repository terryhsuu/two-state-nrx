"""Error rates and gains from the counts written by :mod:`statefulnrx.evaluate`.

``counts`` is a dict of arrays or an opened ``.npz`` file, ``receiver`` a name such as
``statefulnrx_s0``. Sessions are the independent units: slots of one session share a channel.
"""
from __future__ import annotations

from typing import Mapping, Sequence, Tuple

import numpy as np

Counts = Mapping[str, np.ndarray]


def ber(counts: Counts, test_set: str, receiver: str) -> float:
    """Uncoded bit error rate over all slots."""
    errors = counts[f"{test_set}/{receiver}/bit_errors"]
    return float(errors.sum() / (counts[f"{test_set}/bits"].sum() * float(errors.shape[1])))


def bler(counts: Counts, test_set: str, receiver: str) -> float:
    """Fraction of slots that fail after channel decoding."""
    return float(counts[f"{test_set}/{receiver}/block_errors"].mean())


def ber_gain(counts: Counts, test_set: str, reference: str = "deeprx",
             receiver: str = "statefulnrx", seeds: Sequence[int] = (0, 1, 2)) -> np.ndarray:
    """BER of the reference over that of the receiver, for each training seed."""
    return np.array([ber(counts, test_set, f"{reference}_s{k}")
                     / ber(counts, test_set, f"{receiver}_s{k}") for k in seeds])


def ber_gain_interval(counts: Counts, test_set: str, reference: str = "deeprx",
                      receiver: str = "statefulnrx", seeds: Sequence[int] = (0, 1, 2),
                      resamples: int = 10_000) -> Tuple[float, float]:
    """95% interval of the mean gain over the seeds, by resampling the test sessions. Every
    receiver sees the same resampled sessions."""
    n = len(counts[f"{test_set}/bits"])
    draws = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=resamples)

    def errors(name: str) -> np.ndarray:
        return draws @ counts[f"{test_set}/{name}/bit_errors"].sum(1).astype(np.float64)

    gain = np.mean([errors(f"{reference}_s{k}") / np.maximum(errors(f"{receiver}_s{k}"), 1e-9)
                    for k in seeds], axis=0)
    low, high = np.percentile(gain, [2.5, 97.5])
    return float(low), float(high)


def snr_at(snrs_db: Sequence[float], error_rates: Sequence[float], target: float) -> float:
    """SNR at which a falling curve first reaches ``target`` (linear in dB and log error rate);
    NaN if it never does."""
    for i in range(len(snrs_db) - 1):
        (x0, x1), (y0, y1) = snrs_db[i:i + 2], error_rates[i:i + 2]
        if y0 >= target > y1 > 0:
            return float(x0 + (x1 - x0) * np.log(target / y0) / np.log(y1 / y0))
    return float("nan")
