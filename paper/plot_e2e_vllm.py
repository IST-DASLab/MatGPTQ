"""vLLM throughput against batch size: vllm_batch_speedup and vllm_batch_tokps."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BIT_COLORS = {2: "#0d366b", 3: "#184f95", 4: "#256abf", 6: "#3987e5", 8: "#6da7ec"}
BIT_MARKERS = {2: "o", 3: "s", 4: "^", 6: "D", 8: "v"}
MARLIN_COLOR = "#e07b39"
FP16_COLOR = "#6b6b6b"


def draw(curves, batches, fp16, absolute, ylabel):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for name, data, color, marker in curves:
        if name == "fp16" and not absolute:
            continue  # the speedup figure draws fp16 as the line at 1
        xs = [b for b in batches if b in data]
        ys = [data[b] if absolute else data[b] / fp16[b] for b in xs]
        if name == "fp16":
            ax.plot(xs, ys, color=color, ls="--", marker=marker, ms=5, lw=1.4, label=name, zorder=2)
        else:
            ax.plot(xs, ys, color=color, ls="-", marker=marker, ms=5, lw=1.8, label=name, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(batches)
    ax.set_xticklabels([str(b) for b in batches])
    ax.set_xlabel("batch size", fontsize=10)
    if absolute:
        # throughput spans ~100x across the batch axis: a log axis keeps batch 1 readable
        ax.set_yscale("log")
        lo = min(v for _, d, *_ in curves for v in d.values())
        hi = max(v for _, d, *_ in curves for v in d.values())
        ticks = [t for t in (25, 50, 100, 200, 500, 1000, 2000, 5000, 10000) if lo / 1.5 <= t <= hi * 1.5]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:,}" for t in ticks])
        ax.minorticks_off()
        ax.set_ylim(lo / 1.25, hi * 1.25)
        ax.set_ylabel(ylabel, fontsize=10)
    else:
        ax.axhline(1.0, color=FP16_COLOR, ls="--", lw=1.2, zorder=2, label="fp16")
        ax.set_ylabel("speedup over fp16", fontsize=10)
        ax.set_ylim(0, max(v / fp16[b] for _, d, *_ in curves for b, v in d.items() if b in fp16) * 1.08)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, ncol=2, loc="upper left" if absolute else "lower left")
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_json")
    parser.add_argument("--metric", choices=["decode", "e2e"], default="decode",
                        help="tokens/s of the decode loop alone, or of whole requests (prefill included)")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    series = {}
    for r in json.load(open(args.results_json)):
        series.setdefault(r["label"], {})[r["batch_size"]] = r[f"{args.metric}_tok_per_s"]
    batches = sorted({b for data in series.values() for b in data})
    fp16 = series["vllm-fp16"]
    curves = [("fp16", fp16, FP16_COLOR, "x")]
    curves += [("Marlin 4-bit", data, MARLIN_COLOR, "P") for label, data in series.items() if "marlin" in label]
    curves += [(f"MatGPTQ {b}-bit", series[f"vllm-matgptq-{b}bit"], BIT_COLORS[b], BIT_MARKERS[b])
               for b in sorted(BIT_COLORS) if f"vllm-matgptq-{b}bit" in series]

    for name, absolute in (("vllm_batch_speedup", False), ("vllm_batch_tokps", True)):
        fig = draw(curves, batches, fp16, absolute, "decode tokens/s (all sequences)" if args.metric == "decode"
                   else "tokens/s incl. prefill (all sequences)")
        for ext in ("pdf", "svg"):
            fig.savefig(args.out / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {args.out / name}.{{pdf,svg}}")


if __name__ == "__main__":
    main()
