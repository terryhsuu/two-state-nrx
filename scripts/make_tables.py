"""Prints the tables of docs/results.md from the counts in results/.

    python scripts/make_tables.py
"""
import json
from pathlib import Path

import numpy as np

from statefulnrx.analysis import jakes_correlation
from statefulnrx.metrics import ber, ber_gain, ber_gain_interval, bler, snr_at
from statefulnrx.testsets import SNRS_DB, SPEEDS_KMH

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEEDS = (0, 1, 2)
NAMES = {"deeprx": "DeepRx", "statefulnrx": "StatefulNRX", "lmmse": "LMMSE",
         "genie-lmmse": "genie LMMSE"}
NEURAL = ("deeprx", "statefulnrx")


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    print("\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines))


def mean(metric, counts, test_set, receiver):
    names = [receiver] if "lmmse" in receiver else [f"{receiver}_s{k}" for k in SEEDS]
    return float(np.mean([metric(counts, test_set, n) for n in names]))


def gain(counts, test_set):
    """Mean gain with its interval, and the gain of each seed."""
    seeds, (low, high) = ber_gain(counts, test_set), ber_gain_interval(counts, test_set)
    return [f"{seeds.mean():.2f} [{low:.2f}, {high:.2f}]", " / ".join(f"{g:.2f}" for g in seeds)]


def main_table():
    main, snr = np.load(RESULTS / "main.npz"), np.load(RESULTS / "snr.npz")
    cells = [(c, r) for c in ("1dmrs", "2dmrs") for r in NEURAL]
    rows = [["BER [10⁻³]"] + [f"{1e3 * mean(ber, main, *c):.2f}" for c in cells],
            ["BLER"] + [f"{100 * mean(bler, main, *c):.2f} %" for c in cells]]
    for level in (0.1, 0.01):
        curves = [[mean(bler, snr, f"{c}-snr{s}", r) for s in SNRS_DB] for c, r in cells]
        rows.append([f"SNR for {level:.0%} BLER"]
                    + [f"{snr_at(SNRS_DB, y, level):.2f} dB" for y in curves])
    table(["", "1 DMRS, DeepRx", "1 DMRS, StatefulNRX", "2 DMRS, DeepRx", "2 DMRS, StatefulNRX"],
          rows)
    print()
    table(["", "BER gain [95 %]", "per seed"],
          [["1 DMRS symbol"] + gain(main, "1dmrs"), ["2 DMRS symbols"] + gain(main, "2dmrs")])


def snr_table(configuration):
    counts = np.load(RESULTS / "snr.npz")
    table(["SNR", *NAMES.values()],
          [[f"{s} dB"] + [f"{mean(bler, counts, f'{configuration}-snr{s}', r):.2g}" for r in NAMES]
           for s in SNRS_DB])


def gain_table(file, rows):
    counts = np.load(RESULTS / file)
    table(["", "BER [10⁻³], DeepRx", "BER [10⁻³], StatefulNRX", "BER gain [95 %]", "per seed",
           "BLER, DeepRx", "BLER, StatefulNRX"],
          [[label] + [f"{1e3 * mean(ber, counts, s, r):.2f}" for r in NEURAL] + gain(counts, s)
           + [f"{100 * mean(bler, counts, s, r):.2f} %" for r in NEURAL] for s, label in rows])


def speed_table(num_dmrs):
    gain_table("speed.npz", [(f"{num_dmrs}dmrs-speed{v}", f"{v} km/h") for v in SPEEDS_KMH])


def other_conditions_table():
    gain_table("other_conditions.npz", [
        ("1dmrs-tdle", "TDL-E, 1 DMRS"), ("2dmrs-tdle", "TDL-E, 2 DMRS"),
        ("1dmrs-delay600", "300–600 ns, 1 DMRS"), ("2dmrs-delay600", "300–600 ns, 2 DMRS"),
        ("1dmrs-128slots", "128 slots, 1 DMRS")])


def fast_state_table(speeds=(3, 30, 120, 250)):
    results = json.loads((RESULTS / "states.json").read_text()).values()

    def average(speed, key, scale=lambda x: x):
        return np.mean([scale(r["fast_state"][str(speed)][key]) for r in results], axis=0)

    def db(x):
        return 10 * np.log10(x)

    def at(values):
        return " / ".join(f"{values[i]:.1f}" for i in (0, 6, 13))

    rows = []
    for v in speeds:
        rho = jakes_correlation(v)
        rows.append([f"{v} km/h", f"{average(v, 'state_nmse', db):.1f}",
                     at(average(v, "prior_nmse", db)), at(db(1 - rho ** 2)),
                     f"{average(v, 'coefficients')[13]:.2f}", f"{rho[13]:.2f}"])
    table(["speed", "state [dB]", "prediction, symbols 0 / 6 / 13 [dB]",
           "limit, symbols 0 / 6 / 13 [dB]", "$`a_{13}`$", "best $`a_{13}`$"], rows)


def slow_state_table():
    results = json.loads((RESULTS / "states.json").read_text()).values()
    table(["", "SNR", "delay spread", "speed"],
          [[f"after {t} slot{'s' * (t > 1)}"]
           + [f"{np.mean([r['slow_state'][k][t - 1] for r in results]):.2f}"
              for k in ("snr", "delay_spread", "log10_speed")] for t in (1, 8, 31)])


TABLES = {
    "Main results": main_table,
    "BLER against SNR, 1 DMRS symbol": lambda: snr_table("1dmrs"),
    "BLER against SNR, 2 DMRS symbols": lambda: snr_table("2dmrs"),
    "UE speed, 1 DMRS symbol": lambda: speed_table(1),
    "UE speed, 2 DMRS symbols": lambda: speed_table(2),
    "Other conditions": other_conditions_table,
    "Fast state": fast_state_table,
    "Slow state": slow_state_table,
}

if __name__ == "__main__":
    for title, make in TABLES.items():
        print(f"\n### {title}\n")
        make()
