"""Benchmark GPTQ and MatGPTQ column and layer runtimes."""
import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.gptq import GPTQ  # noqa: E402
from src.mat_gptq import MatGPTQ  # noqa: E402
from src.quant_utils_gptq import quantize as gptq_quantize  # noqa: E402
from src.quant_utils_matgpqt import quantize as matgptq_quantize  # noqa: E402

BITS = [3, 4, 8]
BIT_WEIGHTS = {b: 1.0 for b in BITS}
# (label, output size, input size, modules per Llama-3.1-8B layer)
SHAPES = [("k/v", 1024, 4096, 2), ("q/o", 4096, 4096, 2), ("gate/up", 14336, 4096, 2), ("down", 4096, 14336, 1)]
CONFIG = dict(perchannel=True, group_size=128, sym=False, rel_damp=1e-2, block_size=128, act_order=True)


def wall_s(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def call_ms(fn, warmup=10, reps=50, samples=7):
    """Return median mean call time in milliseconds."""
    for _ in range(warmup):
        fn()
    return statistics.median(wall_s(lambda: [fn() for _ in range(reps)]) for _ in range(samples)) * 1e3 / reps


def column_ms(rows):
    """Time one column: average GPTQ bitwidths and joint MatGPTQ."""
    gen = torch.Generator("cuda").manual_seed(rows)
    x = torch.randn(rows, 1, device="cuda", generator=gen)
    scale = 0.005 + 0.02 * torch.rand(rows, 1, device="cuda", generator=gen)
    zero = torch.full((rows, 1), 128.0, device="cuda")
    maxq = {b: torch.tensor(2**b - 1, device="cuda") for b in BITS}
    gptq = statistics.mean(call_ms(lambda b=b: gptq_quantize(x, scale, zero, maxq[b])) for b in BITS)
    mat = call_ms(lambda: matgptq_quantize(x, scale, zero, maxq[max(BITS)], BITS, BIT_WEIGHTS))
    return gptq, mat


def pass_s(rows, cols, bits, seed):
    """Time a full layer pass; bits=None selects MatGPTQ."""
    gc.collect()
    torch.cuda.empty_cache()
    layer = nn.Linear(cols, rows, bias=False, device="cuda", dtype=torch.float16)
    layer.weight.data.normal_(0.0, 0.02, generator=torch.Generator("cuda").manual_seed(seed))
    if bits is None:
        handle = MatGPTQ(layer, bitwidth_options=BITS, bitwidth_weights=BIT_WEIGHTS, **CONFIG)
    else:
        handle = GPTQ(layer, bitwidth=bits, **CONFIG)
    # Distinct Hessian entries exercise activation order.
    handle.H = torch.diag(torch.linspace(1.0, 2.0, cols, device="cuda"))
    return wall_s(handle.quantize)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=3, help="complete passes per method and shape (median)")
    parser.add_argument("--out", type=Path, help="also write the LaTeX table here")
    args = parser.parse_args()

    columns = {rows: column_ms(rows) for rows in sorted({rows for _, rows, _, _ in SHAPES})}
    pass_s(128, 128, BITS[0], 0), pass_s(128, 128, None, 0)  # Warm up cuSOLVER and allocation.
    body, totals = [], [0.0, 0.0, 0.0]
    for label, rows, cols, count in SHAPES:
        median = lambda bits: statistics.median(pass_s(rows, cols, bits, seed) for seed in range(args.samples))
        gptq = [median(b) for b in BITS]
        mat = median(None)
        print(f"{label}: GPTQ {' '.join(f'{t:.2f}' for t in gptq)} s, MatGPTQ {mat:.2f} s", flush=True)
        row = [statistics.mean(gptq), sum(gptq), mat]
        totals = [t + count * r for t, r in zip(totals, row)]
        body.append(f"    {label} ({rows}$\\times${cols}) & {columns[rows][0]:.4f} & {columns[rows][1]:.4f} & "
                    f"{row[0]:.2f} & {row[1]:.2f} & {row[2]:.2f} & {row[1] / row[2]:.2f}$\\times$ \\\\")
    body += ["    \\midrule",
             f"    Layer total & -- & -- & {totals[0]:.2f} & {totals[1]:.2f} & {totals[2]:.2f} & "
             f"{totals[1] / totals[2]:.2f}$\\times$ \\\\"]

    table = "\n".join([
        "\\begin{table}[h]",
        "    \\centering",
        "    \\scriptsize",
        "    \\caption{Runtime comparison of per-column functions and full quantization passes. GPTQ$\\times$3 is the "
        "sum of separate 3-, 4-, and 8-bit GPTQ passes. Speedup is (GPTQ$\\times$3)/MatGPTQ.}",
        "    \\begin{tabular}{l|rr|rrrr}",
        "    \\toprule",
        "    & \\multicolumn{2}{c|}{Per-column function (ms)} & \\multicolumn{4}{c}{Complete pass (s)} \\\\",
        "    \\cmidrule{2-3} \\cmidrule{4-7}",
        "    Shape & \\texttt{quant} & \\texttt{quant\\_MatGPTQ} & GPTQ & GPTQ$\\times$3 & MatGPTQ & Speedup \\\\",
        "    \\midrule",
        *body,
        "    \\bottomrule",
        "    \\end{tabular}",
        "    \\label{tab:matgptq-complete-pass-runtime}",
        "\\end{table}",
        ""])
    print(table)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table)


if __name__ == "__main__":
    main()
