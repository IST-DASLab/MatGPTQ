"""Slicing figures: slicing_mapping and slicing_rms_sym."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

MSB, LA, RAW = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
# (key, block label, legend label, colour), top to bottom
RULES = (("raw", "raw MSB truncation", "raw", RAW),
         ("la", "lookahead (MatQuant)", "LA", LA),
         ("msb", "MSB + recentre (ours)", "ours", MSB))
# one line per block: what the reader should see in it
FLAW = {"raw": "cells nest · levels at cell edge",
        "la": "cells don't nest · top cell clamped",
        "msb": "cells nest · levels centred"}


# MatQuant's lookahead slicing and dequantisation, verbatim from its reference implementation
def slice(x, master_bitwidth, slice_bitwidth):
    if slice_bitwidth == master_bitwidth:
        return x
    drop = master_bitwidth - slice_bitwidth
    floor = x >> drop
    round_bit = (x >> (drop - 1)) & 1
    rounded = torch.clamp(floor + round_bit, 0, 2**slice_bitwidth - 1)
    return rounded


def dequantize(q, scale, zero):
    return scale * (q - zero)


def dequantize_matryoshka(q, scale, zero, master_bitwidth, slice_bitwidth):
    x_sliced = slice(q, master_bitwidth, slice_bitwidth)
    x_shifted = x_sliced << (master_bitwidth - slice_bitwidth)
    return dequantize(x_shifted, scale, zero)


def slice_code(rule, q, b):
    if rule in ("msb", "raw"):
        return q >> (8 - b)
    return int(slice(torch.tensor(q), 8, b))


def level(rule, q, b):
    """The master-code value a slice code reconstructs to."""
    d = 8 - b
    return (slice_code(rule, q, b) << d) + ((2 ** d - 1) / 2 if rule == "msb" else 0)


def cells(rule, b):
    """[start, end) master-code runs that share one slice code, with their level."""
    out, start = [], 0
    for q in range(1, 257):
        if q == 256 or slice_code(rule, q, b) != slice_code(rule, start, b):
            out.append((start, q, level(rule, start, b)))
            start = q
    return out


def gaussian_errors(bits, groups=20000, group_size=128, seed=0):
    """Slice error, in slice steps, of every weight of symmetric min-max RTN masters."""
    x = np.random.default_rng(seed).standard_normal((groups, group_size))
    lo, hi = x.min(1, keepdims=True), x.max(1, keepdims=True)
    hi = np.maximum(-lo, hi)
    lo = -hi
    s = (hi - lo) / 255
    z = np.full_like(s, 128.0)
    u = (x / s + z).ravel()  # weights in master-code units
    q = np.clip(np.round(u), 0, 255).astype(np.int64)
    w = torch.from_numpy(x.ravel())
    qt, st, zt = (torch.from_numpy(np.broadcast_to(a, x.shape).ravel().copy()) for a in (q.reshape(x.shape), s, z))
    err = {}
    for rule, *_ in RULES:
        for b in bits:
            if rule == "la":  # through MatQuant's own dequantisation
                w_hat = dequantize_matryoshka(qt, st, zt, 8, b)
                err[rule, b] = ((w_hat - w) / (st * 2 ** (8 - b))).numpy()
            else:
                lv = np.array([level(rule, c, b) for c in range(256)])[q]
                err[rule, b] = (lv - u) / 2 ** (8 - b)
    return err


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2.5, color=INK2, labelsize=7)


def figure_mapping(bits=(4, 3, 2)):
    fig, ax = plt.subplots(figsize=(3.9, 3.6))
    style(ax)
    h, rows, top = 0.74, [], 0.0
    for rule, name, _, col in RULES:
        ax.add_patch(Rectangle((0, top + 0.55), 5, 0.42, facecolor=col, edgecolor="none", clip_on=False))
        ax.text(8, top + 0.76, name, fontsize=7.5, color=INK, va="center", fontweight="bold")
        ax.text(256, top + 0.76, FLAW[rule], fontsize=6.3, color=INK2, va="center", ha="right")
        for r, b in enumerate(bits):
            y = top - r * 0.95
            rows.append((y, f"{b}-bit"))
            cs = cells(rule, b)
            for i, (a, e, lv) in enumerate(cs):
                ax.add_patch(Rectangle((a, y - h / 2), e - a, h, facecolor=col, alpha=0.2 if i % 2 else 0.42,
                                       edgecolor="none"))
                ax.plot([a, a], [y - h / 2, y + h / 2], color="white", lw=0.9)
                ax.plot(lv + 0.5, y, "o", ms=3.2 if b > 3 else 4, color=col, mec="white", mew=0.6,
                        clip_on=False, zorder=4)
            if rule == "la":  # the top run, where rounding clamps
                a, e, _ = cs[-1]
                ax.add_patch(Rectangle((a, y - h / 2), e - a, h, facecolor="none", edgecolor=INK2,
                                       hatch="/////", lw=0))
        # the coarsest slice's cell edges, carried through the finer rows: they only
        # coincide with the finer rows' edges when the cells nest
        y0, y1 = top - (len(bits) - 1) * 0.95 - h / 2, top + h / 2
        for a, _, _ in cells(rule, bits[-1])[1:]:
            ax.plot([a, a], [y0, y1], color=INK, lw=0.7, ls=(0, (2, 1.5)), zorder=3)
        top -= len(bits) * 0.95 + 1.0
    ax.set_xlim(0, 256)
    ax.set_ylim(rows[-1][0] - 0.6, 1.1)
    ax.set_xticks([0, 64, 128, 192, 256])
    ax.set_yticks([y for y, _ in rows])
    ax.set_yticklabels([l for _, l in rows], fontsize=6.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("8-bit master code", fontsize=8)
    handles = [Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=INK2, hatch="/////", lw=0),
               plt.Line2D([], [], color=INK, lw=0.7, ls=(0, (2, 1.5)))]
    fig.legend(handles, ["clamped by rounding", "2-bit cell edges"], loc="lower center", ncol=2, frameon=False,
               fontsize=7, bbox_to_anchor=(0.5, -0.005), handlelength=1.8, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def figure_rms(err, bits):
    # width 2.6 against the mapping's 3.9 at the same height: the 0.4 : 0.6 split of the
    # LaTeX subfigures, so both scale alike and the fonts come out the same size
    fig, ax = plt.subplots(figsize=(2.6, 3.6))
    style(ax)
    w = 0.75 / len(RULES)
    for k, (rule, _, _, col) in enumerate(RULES):
        xs = np.arange(len(bits)) + (k - (len(RULES) - 1) / 2) * w * 1.12
        rms = [np.sqrt((err[rule, b] ** 2).mean()) for b in bits]
        ax.bar(xs, rms, width=w, color=col, zorder=2)
        for x, v in zip(xs, rms):
            ax.text(x, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=5.2, color=INK)
    ax.set_yticks([0, 0.5])
    ax.set_yticklabels(["0", "½"])
    ax.set_xticks(range(len(bits)))
    ax.set_xticklabels([f"{b}-bit" for b in bits])
    ax.set_xlim(-0.6, len(bits) - 0.4)
    ax.set_ylim(0, max(0.66, 1.12 * max(np.sqrt((err[k] ** 2).mean()) for k in err)))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel("RMS error / step", fontsize=7.5)
    handles = [Rectangle((0, 0), 1, 1, color=col) for *_, col in RULES]
    fig.legend(handles, [r[2] for r in RULES], loc="lower center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.005), handlelength=1.0, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "pdf.fonttype": 42, "hatch.linewidth": 0.5})
    bits = (6, 4, 3, 2)
    for name, fig in (("slicing_mapping", figure_mapping()), ("slicing_rms_sym", figure_rms(gaussian_errors(bits), bits))):
        for ext in ("pdf", "svg"):
            fig.savefig(args.out / f"{name}.{ext}")
        plt.close(fig)
        print(f"wrote {args.out / name}.{{pdf,svg}}")


if __name__ == "__main__":
    main()
