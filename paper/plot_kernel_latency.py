"""Kernel latency figures: speedup and speedup_absolute."""
import argparse
import csv
import glob
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# panel order; shapes not listed follow
SHAPE_ORDER = {s: i for i, s in enumerate([
    (4096, 4096), (4096, 14336), (14336, 4096), (4096, 12288),
    (12288, 4096), (8192, 8192), (8192, 28672), (28672, 8192)])}
# one hue, darkest at the lowest bitwidth, so it survives greyscale and colour-vision deficiency
BIT_COLORS = {2: "#0d366b", 3: "#184f95", 4: "#256abf", 6: "#3987e5", 8: "#6da7ec"}
BIT_MARKERS = {2: "o", 3: "s", 4: "D", 6: "^", 8: "X"}
FP16_COLOR = "#6b6f76"
HEADER_INK = "#3f454d"
# CSV column -> (legend label, colour, marker); dashed with hollow markers
MARLIN = {"marlin": ("Marlin W4A16", "#a33c17", "v"),
          "marlin_w8a16": ("Marlin W8A16", "#e8873c", "P")}
ANYBCQ_COLOR = "#0d9488"


def read_sweep(directories, prefix):
    """{(M, N): {column: [values, one per batch size]}} for every <prefix>-latency_*.csv."""
    sweep = {}
    for directory in directories:
        for path in glob.glob(os.path.join(directory, f"{prefix}-latency_M*.csv")):
            m = re.search(r"-latency_M(\d+)_N(\d+)_gs-?\d+_\w+\.csv$", path)
            with open(path) as fh:
                rows = list(csv.DictReader(fh))
            sweep[int(m[1]), int(m[2])] = {col: [float(r[col]) for r in rows] for col in rows[0]}
    return sweep


def plot(matgptq, marlin, anybcq, absolute):
    shapes = sorted(matgptq, key=lambda s: SHAPE_ORDER.get(s, len(SHAPE_ORDER)))
    bits = sorted(int(c.split("-")[0]) for c in matgptq[shapes[0]] if c.endswith("-bit (ms)"))
    batches = [int(b) for b in matgptq[shapes[0]]["batch_size"]]
    # speedup over the fp16 time of the same sweep, or the latency itself in microseconds
    value = lambda t, q: 1000 * q if absolute else t / q

    ncol = min(4, len(shapes))
    nrow = -(-len(shapes) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3.5, nrow * 2.9), sharex=True, squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(shapes):]:
        ax.set_visible(False)
    for i, (ax, shape) in enumerate(zip(axes, shapes)):
        mat = matgptq[shape]
        bs = [int(b) for b in mat["batch_size"]]
        if absolute:
            ax.plot(bs, [1000 * t for t in mat["torch (ms)"]], color=FP16_COLOR, ls="--", lw=1.2,
                    marker="o", ms=3.5, mfc="white", zorder=1)
        else:
            ax.axhline(1.0, color=FP16_COLOR, ls="--", lw=1.2, zorder=1)
        for b in bits:
            ax.plot(bs, [value(t, q) for t, q in zip(mat["torch (ms)"], mat[f"{b}-bit (ms)"])],
                    color=BIT_COLORS[b], lw=1.6, marker=BIT_MARKERS[b], ms=4, zorder=3)
        ref = marlin.get(shape, {})
        for kernel, (_, color, marker) in MARLIN.items():
            if f"{kernel} (ms)" in ref:
                ax.plot([int(b) for b in ref["batch_size"]],
                        [value(t, q) for t, q in zip(ref["torch_dq (ms)"], ref[f"{kernel} (ms)"])],
                        color=color, lw=1.6, ls="--", marker=marker, ms=4.5, mfc="none", mew=1.4, zorder=2)
        single = anybcq.get(shape)
        if single and 1.0 in single["batch_size"]:
            i1 = single["batch_size"].index(1.0)
            for b in bits:
                if f"{b}-bit (ms)" in single:
                    ax.plot([1], [value(single["torch (ms)"][i1], single[f"{b}-bit (ms)"][i1])],
                            color=ANYBCQ_COLOR, ls="none", marker=BIT_MARKERS[b], ms=5.5, mec="white",
                            mew=0.7, zorder=4)
        ax.set_xscale("log", base=2)
        ax.set_xticks(batches)
        ax.set_xticklabels(batches)
        ax.grid(True, alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        ax.set_title(f"{shape[0]}x{shape[1]}", fontsize=10)
        if i % ncol == 0:
            ax.set_ylabel("latency (µs)" if absolute else "speedup (x)")
        if i >= len(shapes) - ncol:
            ax.set_xlabel("batch size")

    legend(fig, bits, marlin, anybcq, "fp16" if absolute else "fp16 parity")
    fig.tight_layout(rect=[0, 0, 1, 0.822])
    return fig


def legend(fig, bits, marlin, anybcq, fp16_label):
    """One boxed key, a row per implementation: a bold header, then its entries. The
    header column keeps each AnyBCQ marker under the MatGPTQ entry of its bitwidth."""
    text = lambda label: Line2D([], [], ls="none", marker="none", label=label)
    rows = [[text("MatGPTQ")] + [Line2D([], [], color=BIT_COLORS[b], lw=1.8, marker=BIT_MARKERS[b], ms=5,
                                        label=f"{b}-bit") for b in bits]]
    if anybcq:
        rows.append([text("AnyBCQ · batch 1")] +
                    [Line2D([], [], color=ANYBCQ_COLOR, ls="none", marker=BIT_MARKERS[b], ms=6, mec="white",
                            mew=0.7, label=f"{b}-bit") for b in bits])
    drawn = {k for cols in marlin.values() for k in MARLIN if f"{k} (ms)" in cols}
    rows.append([text("reference")] +
                [Line2D([], [], color=color, lw=1.8, ls="--", marker=marker, ms=5, mfc="none", mew=1.4,
                        label=label) for k, (label, color, marker) in MARLIN.items() if k in drawn] +
                [Line2D([], [], color=FP16_COLOR, lw=1.4, ls="--", label=fp16_label)])

    ncol = max(len(r) for r in rows)
    handles = [h for r in rows for h in r + [text("")] * (ncol - len(r))]
    # matplotlib fills legend columns first; reorder so each row reads left to right
    nrow = len(rows)
    handles = [handles[(k % nrow) * ncol + k // nrow] for k in range(len(handles))]
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=ncol,
                     fontsize=9, frameon=True, framealpha=1.0, borderpad=0.8, labelspacing=0.7,
                     columnspacing=1.5, handlelength=1.9, handletextpad=0.6)
    leg.get_frame().set_edgecolor("#d7dade")
    leg.get_frame().set_facecolor("#fcfcfd")
    leg.get_frame().set_linewidth(0.8)
    for t in leg.get_texts()[:nrow]:  # column 0: the row headers
        t.set_fontweight("bold")
        t.set_color(HEADER_INK)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs="+", help="directories holding the CSVs")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sweeps = [read_sweep(args.dirs, prefix) for prefix in ("matgptq", "marlin", "anybcq")]
    if not sweeps[0]:
        raise SystemExit(f"no matgptq-latency_*.csv in {' '.join(args.dirs)}")
    for name, absolute in (("speedup", False), ("speedup_absolute", True)):
        fig = plot(*sweeps, absolute)
        for ext in ("pdf", "svg"):
            fig.savefig(args.out / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {args.out / name}.{{pdf,svg}}")


if __name__ == "__main__":
    main()
