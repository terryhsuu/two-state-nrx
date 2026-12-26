"""Draws the figures of the results from the counts in results/ into assets/.

    python scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from statefulnrx.analysis import jakes_correlation
from statefulnrx.metrics import ber_gain, ber_gain_interval, bler
from statefulnrx.testsets import SNRS_DB, SPEEDS_KMH

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (0, 1, 2)
TEXT, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f2f2f2"
CONFIGURATIONS = (("2dmrs", "2 DMRS symbols per slot"), ("1dmrs", "1 DMRS symbol per slot"))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10,
    "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": TEXT,
    "text.color": TEXT, "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.facecolor": "white"})


def save(fig, name):
    path = ROOT / "assets" / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.06)
    print(f"wrote {path}")


def bler_curve(counts, configuration, receiver):
    names = [f"{receiver}_s{k}" for k in SEEDS] if "lmmse" not in receiver else [receiver]
    return np.array([np.mean([bler(counts, f"{configuration}-snr{snr}", n) for n in names])
                     for snr in SNRS_DB])


def draw_bler():
    counts = np.load(ROOT / "results" / "snr.npz")
    styles = (("lmmse", "LMMSE", "#8a8a8a", "v", (3, 1.2)),
              ("genie-lmmse", "genie LMMSE", "#262626", "D", (6, 1.5, 1, 1.5)),
              ("deeprx", "DeepRx", "#00a383", "^", (1.5, 1.2)),
              ("statefulnrx", "StatefulNRX", "#257de0", "o", ()))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), sharey=True, gridspec_kw={"wspace": 0.07})
    for ax, (configuration, title) in zip(axes, CONFIGURATIONS, strict=True):
        for low, high in ((SNRS_DB[0] - 1, 18.5), (33.5, SNRS_DB[-1] + 1)):
            ax.axvspan(low, high, color=BAND, lw=0, zorder=0)
        for name, label, color, marker, dashes in styles:
            y = bler_curve(counts, configuration, name)
            ax.plot(SNRS_DB, np.where(y > 0, y, np.nan), color=color, marker=marker, ms=4.5, lw=1.5,
                    dashes=dashes, mec="white", mew=0.6, label=label)
        ax.set(yscale="log", ylim=(1e-4, 1.3), xlim=(SNRS_DB[0] - 1, SNRS_DB[-1] + 1),
               xlabel="SNR per resource element [dB]", title=title)
    axes[0].set_ylabel("block error rate, code rate 0.9")
    axes[1].legend(*[x[::-1] for x in axes[1].get_legend_handles_labels()], loc="lower left",
                   fontsize=9)
    save(fig, "bler.png")


def draw_speed():
    counts = np.load(ROOT / "results" / "speed.npz")
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    ax.axvspan(120, 272, color=BAND, lw=0, zorder=0)
    ax.text(126, 2.04, "faster than in training", va="top", color=MUTED, fontsize=8.5)
    ax.axhline(1.0, color=MUTED, lw=0.9)
    for configuration, label, color, marker, dashes, shift in (
            ("1dmrs", "1 DMRS symbol", "#257de0", "o", (), -1.5),
            ("2dmrs", "2 DMRS symbols", "#0f4a96", "s", (4, 1.5), 1.5)):
        names = [f"{configuration}-speed{v}" for v in SPEEDS_KMH]
        gain = np.array([ber_gain(counts, n).mean() for n in names])
        interval = np.array([ber_gain_interval(counts, n) for n in names])
        x = np.array(SPEEDS_KMH) + shift
        ax.plot(x, gain, color=color, marker=marker, ms=5.5, lw=1.7, dashes=dashes, mec="white",
                mew=0.7, label=label, zorder=3)
        ax.errorbar(x, gain, yerr=np.abs(interval.T - gain), fmt="none", ecolor=color, lw=1,
                    capsize=2.5, zorder=2)
        for v, g in zip(x, gain, strict=True):
            if configuration == "1dmrs" and g > 1.2:
                ax.text(v + 4, g - 0.03, f"{g:.2f}", va="top", fontsize=8.5)
    ax.set(xlim=(0, 272), xticks=SPEEDS_KMH, ylim=(0.9, 2.08), xlabel="UE speed [km/h]",
           ylabel="BER of DeepRx / BER of StatefulNRX")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=9)
    save(fig, "speed.png")


def draw_states():
    results = json.loads((ROOT / "results" / "states.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.4), gridspec_kw={"wspace": 0.25})
    symbols = np.arange(14)
    for speed, color in ((3, "#84b9f3"), (30, "#257de0"), (120, "#0f4a96")):
        nmse = np.mean([10 * np.log10(r["fast_state"][str(speed)]["prior_nmse"])
                        for r in results.values()], axis=0)
        a.plot(symbols, 10 * np.log10(1 - jakes_correlation(speed) ** 2), color=color, lw=1.2,
               dashes=(2.5, 1.5))
        a.plot(symbols, nmse, color=color, lw=1.7, marker="o", ms=4, mec="white", mew=0.6)
        a.text(7, nmse[7] + 2, f"{speed} km/h", ha="center", va="bottom", fontsize=9)
    a.text(9.6, -39.5, "theoretical limit (dashed)", ha="center", va="top", color=MUTED,
           fontsize=8.5)
    a.set(xlim=(-0.4, 13.4), ylim=(-50, 3), xticks=range(0, 14, 2),
          xlabel="OFDM symbol of the slot", ylabel="NMSE of the prediction [dB]",
          title="Fast state: predicted channel")
    for key, label, color, marker, at, va in (
            ("snr", "SNR", "#6a4ce2", "s", (3, 0.93), "top"),
            ("delay_spread", "delay spread", "#d9578f", "v", (31, 0.44), "top"),
            ("log10_speed", "speed (Doppler)", "#008a17", "o", (13.5, 0.68), "bottom")):
        r2 = np.mean([r["slow_state"][key] for r in results.values()], axis=0)
        slots = np.arange(1, len(r2) + 1)
        b.plot(slots, r2, color=color, lw=1.7, marker=marker, ms=4.5, mec="white", mew=0.6,
               markevery=[0, 3, 7, 15, 23, 30])
        b.text(*at, label, ha="left" if at[0] < 10 else "right", va=va, fontsize=9)
    b.set(xlim=(0, 32), ylim=(0, 1.05), xticks=(1, 8, 16, 24, 31), xlabel="slots received so far",
          ylabel="$R^2$ of a linear readout", title="Slow state: statistics of the session")
    save(fig, "states.png")


if __name__ == "__main__":
    draw_bler()
    draw_speed()
    draw_states()
