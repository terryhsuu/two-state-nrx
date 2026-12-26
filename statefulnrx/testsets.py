"""The test sets of the paper.

A test set is a distribution of sessions and a number of sessions: ``test_set("1dmrs")``. Session
``i`` of the sets with one and with two DMRS symbols, at every SNR and at every fixed speed has
the same channel parameters, so the sets are paired.

============================ ======== ===========================================================
name                         sessions
============================ ======== ===========================================================
``2dmrs``, ``1dmrs``         384      the distribution of Table II of the paper
``*-snr10.5`` ... ``40.5``   128      one SNR for all sessions, in steps of 2 dB
``*-speed30`` ...            384      one speed for all sessions: 30, 60, 120, 180, 250 km/h
``*-speeds``                 400      3, 30, 120, 250 or 400 km/h, all at 28.5 dB
``*-tdle``                   256      TDL-E, a line-of-sight channel absent from training
``*-delay600``               256      delay spreads of 300-600 ns (training: 30-300 ns)
``1dmrs-128slots``           96       sessions of 128 slots (training: 32)
============================ ======== ===========================================================

``*`` stands for ``2dmrs`` (OFDM symbols 2 and 11) or ``1dmrs`` (OFDM symbol 2).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fnmatch import fnmatch
from typing import Dict, List, Optional

from .simulation import ChannelConfig, PilotConfig, SessionGenerator, SimulationConfig

SNRS_DB = tuple(10.5 + 2 * i for i in range(16))
SPEEDS_KMH = (30, 60, 120, 180, 250)


@dataclass(frozen=True)
class TestSet:
    name: str
    config: SimulationConfig
    num_sessions: int

    __test__ = False          # not a test case for pytest

    def generator(self, device: str = "cuda:0", store_noiseless: bool = False) -> SessionGenerator:
        return SessionGenerator(replace(self.config, device=device), split="test",
                                store_noiseless=store_noiseless)


def _test_sets() -> Dict[str, TestSet]:
    sets = {}

    def add(name: str, num_sessions: int, channel: Optional[dict] = None, **config):
        channel_config = ChannelConfig(**(channel or {}))
        sets[name] = TestSet(name, SimulationConfig(channel=channel_config, **config),
                             num_sessions)

    for n in (2, 1):
        base, pilots = f"{n}dmrs", PilotConfig(num_dmrs_symbols=(n,))
        add(base, 384, pilots=pilots)
        for snr in SNRS_DB:
            add(f"{base}-snr{snr}", 128, pilots=pilots, snr_db=(snr, snr))
        for v in SPEEDS_KMH:
            add(f"{base}-speed{v}", 384, dict(speed_grid_kmh=(float(v),)), pilots=pilots)
        add(f"{base}-speeds", 400, dict(speed_grid_kmh=(3.0, 30.0, 120.0, 250.0, 400.0)),
            pilots=pilots, snr_db=(28.5, 28.5))
        add(f"{base}-tdle", 256, dict(tdl_models=("E",), tdl_weights=None), pilots=pilots)
        add(f"{base}-delay600", 256, dict(delay_spread_ns=(300.0, 600.0)), pilots=pilots)
    add("1dmrs-128slots", 96, pilots=PilotConfig(num_dmrs_symbols=(1,)), num_slots=128)
    return sets


TEST_SETS = _test_sets()


def test_set(name: str) -> TestSet:
    if name not in TEST_SETS:
        raise KeyError(f"unknown test set {name!r}; known: {', '.join(TEST_SETS)}")
    return TEST_SETS[name]


test_set.__test__ = False


def match_test_sets(patterns: List[str]) -> List[TestSet]:
    """Test sets whose name matches one of the patterns, e.g. ``1dmrs-snr*``."""
    found = [s for n, s in TEST_SETS.items() if any(fnmatch(n, p) for p in patterns)]
    if not found:
        raise KeyError(f"no test set matches {patterns}; known: {', '.join(TEST_SETS)}")
    return found
