"""Transformers end-to-end throughput figures, one per prompt/decode shape."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ANYBCQ_COLOR = "#e07b39"
MATGPTQ_COLOR = "#1f3a5f"
BASE_COLOR = "#6b6b6b"
BITS = [2, 3, 4, 6, 8]


def draw(ax, rows, plen, dlen, dense, absolute):
    here = [r for r in rows if r.get("prompt_tokens") == plen and r.get("decode_tokens") == dlen]
    # each metric against its own dense baseline: request vs request, decode loop vs decode loop
    base = {k: next(r[k] for r in here if r["backend"] == "fp16") for k in ("e2e_tok_per_s", "decode_tok_per_s")}
    pick = lambda backend, key: {r["bitwidth"]: r[key] if absolute else r[key] / base[key]
                                 for r in here if r["backend"] == backend}
    top = max(r["decode_tok_per_s"] if absolute else r["decode_tok_per_s"] / base["decode_tok_per_s"]
              for r in here)
    series = [(n, b, c) for n, b, c in (("AnyBCQ", "anybcq", ANYBCQ_COLOR), ("MatGPTQ", "matgptq", MATGPTQ_COLOR))
              if any(r["backend"] == b for r in here)]
    width = 0.38
    offsets = [0.0] if len(series) == 1 else [-0.5, 0.5]
    for i, (label, backend, color) in enumerate(series):
        e2e, decode = pick(backend, "e2e_tok_per_s"), pick(backend, "decode_tok_per_s")
        xs = [j + offsets[i] * width for j in range(len(BITS))]
        got = [e2e.get(b, 0.0) for b in BITS]
        ceiling = [decode.get(b, 0.0) for b in BITS]
        ax.bar(xs, got, width, color=color, label=label, zorder=3)
        ax.bar(xs, [c - g for c, g in zip(ceiling, got)], width, bottom=got, color=color, alpha=0.3, zorder=3)
        for x, g, c in zip(xs, got, ceiling):
            if g:
                ax.text(x, c + 0.008 * top, f"{g:.0f}" if absolute else f"{g:.2f}", ha="center",
                        va="bottom", fontsize=8, color="#333333")
    ax.axhline(base["e2e_tok_per_s"] if absolute else 1.0, color=BASE_COLOR, ls="--", lw=1.2, zorder=2,
               label=f"{dense} ({base['e2e_tok_per_s']:.1f} tok/s)")
    ax.bar([0], [0], color="#999999", alpha=0.3, label="lost to prefill")
    ax.set_xticks(range(len(BITS)))
    ax.set_xticklabels([f"{b}-bit" for b in BITS], fontsize=10)
    ax.set_ylabel("tokens/s (end to end)" if absolute else f"speedup over {dense} (end to end)", fontsize=10)
    ax.set_ylim(0, top * 1.18)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=9, frameon=False, ncol=2, loc="upper right")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_json")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    blob = json.load(open(args.results_json))
    rows, run = blob["results"], blob["args"]
    dense = "bf16" if run.get("dtype") == "bfloat16" else "fp16"
    mode = "compile" if run.get("compile") else "cudagraph"
    for absolute, family in ((False, "e2e_speedup"), (True, "e2e_tokps")):
        for plen, dlen in (tuple(int(v) for v in c.split(":")) for c in run["configs"]):
            fig, ax = plt.subplots(figsize=(6.0, 4.4))
            draw(ax, rows, plen, dlen, dense, absolute)
            fig.tight_layout()
            name = f"{family}_{mode}_p{plen}_d{dlen}"
            for ext in ("pdf", "svg"):
                fig.savefig(args.out / f"{name}.{ext}", bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {args.out / name}.{{pdf,svg}}")


if __name__ == "__main__":
    main()
