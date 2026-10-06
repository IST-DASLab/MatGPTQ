"""Kernel latency sweep: MatGPTQ at 2-8 bits, Marlin W4A16/W8A16 and the fp16 GEMM."""
import argparse
import csv
import os

import torch
import triton.testing

from matgptq_cuda.matgptq_linear import MatGPTQLinear

# plain cuBLAS with full-precision reductions, the baseline every kernel is compared to
torch.backends.cuda.preferred_blas_library("cublas")
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

BITS = [2, 3, 4, 6, 8]
# (M, N) = (output, input) features: the Llama-3.1-8B/70B projections
SHAPES = ["4096x4096", "4096x14336", "14336x4096", "4096x12288",
          "12288x4096", "8192x8192", "8192x28672", "28672x8192"]


def time_ms(fn):
    return triton.testing.do_bench_cudagraph(fn, rep=200, quantiles=[0.5])


def marlin_kernels(m, n, group_size, dtype):
    """{name: (packed weight, scales, workspace, weight type)} for Marlin W4A16 and W8A16."""
    import vllm._custom_ops as ops
    from vllm.scalar_type import scalar_types

    kernels = {}
    for name, bits, qtype in (("marlin", 4, scalar_types.uint4b8), ("marlin_w8a16", 8, scalar_types.uint8b128)):
        # random GPTQ-packed codes, repacked into Marlin's tiled layout; values do not affect latency
        gptq = torch.randint(0, 2**31, (n // (32 // bits), m), dtype=torch.int32, device="cuda")
        packed = ops.gptq_marlin_repack(gptq, torch.empty(0, dtype=torch.int32, device="cuda"), n, m, bits)
        scales = torch.rand(n // group_size, m, dtype=dtype, device="cuda")
        workspace = torch.zeros(max(m // 64 * 16, torch.cuda.get_device_properties(0).multi_processor_count),
                                dtype=torch.int32, device="cuda")
        kernels[name] = (packed, scales, workspace, qtype)
    return kernels


def run_marlin(x, packed, scales, workspace, qtype, m, n):
    import vllm._custom_ops as ops

    empty = torch.empty(0, dtype=torch.int32, device="cuda")  # no act_order
    return ops.marlin_gemm(x, None, packed, None, scales, None, None, None, empty, empty, workspace, qtype,
                           x.shape[0], m, n)


def sweep(m, n, batch_sizes, group_size, dtype, with_marlin):
    torch.manual_seed(1)
    gs = group_size if group_size != -1 else n
    # small integers everywhere: cuBLAS clocks depend on the data, and a power-capped GPU
    # otherwise throttles differently between the baseline and the kernel
    codes = torch.randint(0, 256, (m, n), dtype=torch.uint8)
    scales = torch.randn(m, n // gs, dtype=dtype).round()
    weight = (((codes.to(torch.int32).unflatten(-1, (-1, gs)) - 128) * scales[..., None]).flatten(-2)).cuda()
    # one 8-bit master serves every width: the kernel reads a prefix of its bit planes
    layer = MatGPTQLinear(codes, scales, 8, group_size)
    marlin = marlin_kernels(m, n, gs, dtype) if with_marlin else {}

    rows = []
    for batch in batch_sizes:
        x = torch.randn(batch, n, dtype=dtype).round().cuda()
        row = {"batch_size": batch, "torch (ms)": time_ms(lambda: torch.nn.functional.linear(x, weight))}
        for b in BITS:
            layer.bitwidth = b
            row[f"{b}-bit (ms)"] = time_ms(lambda: layer(x))
        for name, args in marlin.items():
            row[f"{name} (ms)"] = time_ms(lambda: run_marlin(x, *args, m, n))
        rows.append(row)
        print(f"{m}x{n} batch {batch:>3}: " + "  ".join(f"{k.split(' ')[0]} {v:.4f}" for k, v in row.items()
                                                     if k != "batch_size"), flush=True)
    return rows


def write_csv(path, rows, columns):
    with open(path, "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["batch_size"] + [c for _, c in columns])
        for row in rows:
            out.writerow([row["batch_size"]] + [f"{row[k]:.6f}" for k, _ in columns])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="directory for the CSVs")
    parser.add_argument("--shapes", nargs="+", default=SHAPES, help="MxN, output x input features")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 3, 4, 8, 16, 32, 64])
    parser.add_argument("--group-size", type=int, default=128, choices=[-1, 32, 128])
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    try:
        import vllm._custom_ops  # noqa: F401
        with_marlin = True
    except ImportError:
        with_marlin = False
        print("vLLM not installed: skipping Marlin")

    dtype = getattr(torch, args.dtype)
    for shape in args.shapes:
        m, n = map(int, shape.split("x"))
        rows = sweep(m, n, args.batch_sizes, args.group_size, dtype, with_marlin)
        stem = f"M{m}_N{n}_gs{args.group_size}_{args.dtype}.csv"
        write_csv(os.path.join(args.out, f"matgptq-latency_{stem}"), rows,
                  [("torch (ms)", "torch (ms)")] + [(f"{b}-bit (ms)", f"{b}-bit (ms)") for b in BITS])
        if with_marlin:
            write_csv(os.path.join(args.out, f"marlin-latency_{stem}"), rows,
                      [("torch (ms)", "torch_dq (ms)"), ("marlin (ms)", "marlin (ms)"),
                       ("marlin_w8a16 (ms)", "marlin_w8a16 (ms)")])


if __name__ == "__main__":
    main()
