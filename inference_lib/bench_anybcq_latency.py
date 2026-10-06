"""AnyBCQ kernel latency at batch 1; run with AnyBCQ's venv, ANYBCQ_REPO pointing at its checkout."""
import argparse
import csv
import os
import sys

import torch
import triton.testing

sys.path.insert(0, os.environ.get("ANYBCQ_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                              "..", "..", "MatGPTQ-dev", "anybcq")))
from anybcq.inference.AnyBCQLinear import AnyBCQLinear  # noqa: E402

torch.backends.cuda.preferred_blas_library("cublas")
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

BITS = [2, 3, 4, 6, 8]
SHAPES = ["4096x4096", "4096x14336", "14336x4096", "4096x12288",
          "12288x4096", "8192x8192", "8192x28672", "28672x8192"]


def time_ms(fn):
    return triton.testing.do_bench_cudagraph(fn, rep=200, quantiles=[0.5])


def anybcq_linear(m, n, group_size):
    """Every precision packed into one layer; the values do not affect latency."""
    linear = AnyBCQLinear(in_features=n, out_features=m, supported_bits=BITS, group_size=group_size,
                          bias=False, dtype=torch.float16)
    linear.qweight.copy_(torch.randint(-(2**31), 2**31 - 1, linear.qweight.shape, dtype=torch.int32))
    linear.q_bias.normal_()
    for b in BITS:
        getattr(linear, linear.alpha_names[b]).normal_()
        getattr(linear, linear.beta_names[b]).normal_()
    return linear.cuda()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="directory for the CSVs")
    parser.add_argument("--shapes", nargs="+", default=SHAPES, help="MxN, output x input features")
    parser.add_argument("--group-size", type=int, default=128, choices=[-1, 32, 128])
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for shape in args.shapes:
        m, n = map(int, shape.split("x"))
        torch.manual_seed(1)
        x = torch.randn(1, 1, n, dtype=torch.float16).round().cuda()  # (batch, tokens, features)
        weight = torch.randn(m, n, dtype=torch.float16).round().cuda()
        row = [time_ms(lambda: torch.nn.functional.linear(x, weight))]
        layer = anybcq_linear(m, n, args.group_size)
        for b in BITS:
            layer.set_precision(b)
            row.append(time_ms(lambda: layer(x)))
        print(f"{m}x{n}: " + "  ".join(f"{name} {t:.4f}" for name, t in zip(["torch"] + BITS, row)), flush=True)
        with open(os.path.join(args.out, f"anybcq-latency_M{m}_N{n}_gs{args.group_size}_float16.csv"), "w",
                  newline="") as fh:
            out = csv.writer(fh)
            out.writerow(["batch_size", "torch (ms)"] + [f"{b}-bit (ms)" for b in BITS])
            out.writerow([1] + [f"{t:.6f}" for t in row])


if __name__ == "__main__":
    main()
