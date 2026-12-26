"""Draws assets/architecture.png, the block diagram of StatefulNRX."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

DEEPRX, FAST, SLOW, PLAIN = "#ecebff", "#ffe6cc", "#ddf7dd", "#f5f5f5"
BLACK, RED, GREEN = "#1a1a1a", "#b81414", "#0a7a0a"

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "font.size": 9.5})
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.set_xlim(0, 110)
ax.set_ylim(0, 55)
ax.axis("off")


def box(x, y, w, h, text, color, dashed=False, **kw):
    """Box with its lower left corner at (x, y)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", lw=1.1,
                                fc=color, ec=BLACK, ls=(0, (4, 2)) if dashed else "-", zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", zorder=4,
            **{"linespacing": 1.45, **kw})


def line(*points, color=BLACK, dashed=False, head=True, lw=1.6, zorder=2):
    """Line through the points, with an arrow head at the last one."""
    style = dict(color=color, lw=lw, ls=(0, (4, 2)) if dashed else "-", zorder=zorder)
    xs, ys = zip(*points, strict=True)
    ax.plot(xs, ys, solid_capstyle="butt", solid_joinstyle="miter", **style)
    if head:
        (x0, y0), (x1, y1) = points[-2:]
        n = max(abs(x1 - x0), abs(y1 - y0))
        ax.annotate("", (x1, y1), (x1 - 0.01 * (x1 - x0) / n, y1 - 0.01 * (y1 - y0) / n),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=0, mutation_scale=13,
                                    shrinkA=0, shrinkB=0), zorder=zorder + 0.5)


def dot(x, y, color=BLACK):
    ax.plot([x], [y], "o", color=color, ms=4, zorder=5)


MID = 26                                                   # height of the detector's signal path
box(1, 20, 14, 12, "input of slot $t$\n$31\\times14\\times144$", PLAIN)
ax.text(1, 18.8, "22 channels: received signal,\npilots, noise variance\n9 channels: prediction",
        ha="left", va="top", color="#666666", fontsize=8.5, linespacing=1.4)
box(18, 20, 7, 12, "stem\nconv", DEEPRX)
line((15, MID), (18, MID))
centres = [28.5 + 4.6 * i + (3 if i > 2 else 0) for i in range(9)]
previous = 25
for i, x in enumerate(centres):
    line((previous, MID), (x - 1.6, MID))
    box(x - 1.6, 20, 3.2, 12, str(i), DEEPRX if i != 4 else "#cfccff")
    previous = x + 1.6
ax.text(0.5 * (centres[4] + centres[5]), 33, "residual blocks", ha="center", va="bottom",
        color="#666666", fontsize=8.5)
box(78, 21.5, 9, 9, "LLR\nhead", DEEPRX)
line((previous, MID), (78, MID))
line((87, MID), (99, MID))
ax.text(99.8, MID, "LLRs", ha="left", va="center")

# Fast state
box(18, 43, 28, 9,
    "$\\bf{Predict}$ slot $t$\n$\\hat{H}_{t|t-1}[s,k]=a_s\\,\\hat{H}_{t-1|t-1}[k]$", FAST)
box(75, 38, 26, 11, "$\\bf{Update}$\nestimate the channel from $y$,\npilots and soft symbols",
    FAST, fontsize=9)
box(57, 45.5, 8, 4, "delay", "white", dashed=True)
line((88, 49), (88, 52.5), (70, 52.5), (70, 47.5), (65, 47.5), color=RED, dashed=True)
line((57, 47.5), (46, 47.5), color=RED, dashed=True)
line((18, 47.5), (8, 47.5), (8, 32), color=RED, dashed=True)
ax.text(76.5, 53.1, "channel estimate and its variance", ha="left", va="bottom", color=RED,
        fontsize=8.5)
ax.text(7, 40, "prediction", ha="right", va="center", color=RED, fontsize=8.5, rotation=90)
dot(74.5, MID)
line((74.5, MID), (74.5, 36), (82, 36), (82, 38))
ax.text(75.2, 34.9, "floor of the variance", ha="left", va="top", fontsize=8.5)
dot(93, MID)
line((93, MID), (93, 38))

# Slow state
tap = centres[4] + 2.3
dot(tap, MID)
line((tap, MID), (tap, 9), color=BLACK)
box(tap - 7, 2, 14, 7, "average over\nthe slot", SLOW)
box(63, 2, 14, 7, "mean over all\nslots so far", SLOW)
box(81, 2, 8, 7, "MLP", SLOW)
box(94, 3.5, 8, 4, "delay", "white", dashed=True)
line((tap + 7, 5.5), (63, 5.5))
line((77, 5.5), (81, 5.5))
line((89, 5.5), (94, 5.5), color=RED, dashed=True)
bus = 14.5
line((98, 7.5), (98, bus), (tap + 0.8, bus), color=GREEN, head=False)
line((tap - 0.8, bus), (centres[0], bus), color=GREEN, head=False)
for x in centres:
    line((x, bus), (x, 20), color=GREEN, lw=1.2)
cross = 0.5 * (centres[2] + centres[3])
dot(cross, bus, GREEN)
ax.plot([cross - 0.9, cross + 0.9], [MID, MID], color="white", lw=5, zorder=2.2)
line((cross, bus), (cross, 43), color=GREEN, zorder=2.6)
ax.text(cross + 0.7, 38, "$a_s$", color=GREEN, ha="left", va="center")
ax.text(97, bus - 0.7, "channel statistics $\\hat{\\theta}_{t-1}$: condition every block",
        ha="right", va="top", color=GREEN, fontsize=8.5)

# Legend
for y, color, text in ((9.2, DEEPRX, "DeepRx"), (5.9, FAST, "fast state"),
                       (2.6, SLOW, "slow state")):
    ax.add_patch(FancyBboxPatch((1, y), 3, 1.8, boxstyle="round,pad=0,rounding_size=0.3", fc=color,
                                ec=BLACK, lw=0.8))
    ax.text(5, y + 0.9, text, va="center", fontsize=8.5)
for y, color, dashed, text in ((10.1, BLACK, False, "within a slot"),
                               (6.8, RED, True, "from slot to slot"),
                               (3.5, GREEN, False, "conditioning")):
    line((15.5, y), (20, y), color=color, dashed=dashed)
    ax.text(21, y, text, va="center", fontsize=8.5)

out = Path(__file__).resolve().parent.parent / "assets" / "architecture.png"
fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.08, facecolor="white")
print(f"wrote {out}")
