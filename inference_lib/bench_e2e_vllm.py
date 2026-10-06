"""vLLM throughput against batch size, on vLLM's own benchmark code; SLICE_LEVEL picks the MatGPTQ bitwidth."""
import dataclasses
import json
import os
import statistics
import sys

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # flashinfer's sampler compiles at first use: needs nvcc
if os.environ.get("SLICE_LEVEL"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vllm_matgptq  # noqa: F401  registers the "matgptq_quant" method

from vllm import LLM  # noqa: E402
from vllm.benchmarks.datasets import RandomDataset  # noqa: E402
from vllm.benchmarks.throughput import _run_vllm_requests  # noqa: E402
from vllm.engine.arg_utils import EngineArgs  # noqa: E402
from vllm.utils.argparse_utils import FlexibleArgumentParser  # noqa: E402


def main():
    parser = FlexibleArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="the row name, e.g. vllm-matgptq-4bit")
    parser.add_argument("--out", required=True, help="JSON list to append the rows to")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--input-len", type=int, default=32)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--short-len", type=int, default=8, help="the second, shorter generation")
    parser.add_argument("--reps", type=int, default=3, help="timed batches per length, after one warmup")
    EngineArgs.add_cli_args(parser)
    parser.set_defaults(dtype="float16", max_model_len=2048, enable_prefix_caching=False)
    args = parser.parse_args()

    llm = LLM.from_engine_args(EngineArgs.from_cli_args(args))
    dataset = RandomDataset(random_seed=0)

    def seconds(requests):
        run = lambda: _run_vllm_requests(llm, requests, n=1, disable_detokenize=False, do_profile=False,
                                         prequeue_requests=False, enable_lora=False)[0]
        run()  # warmup
        return statistics.median(run() for _ in range(args.reps))

    rows = []
    for batch in args.batch_sizes:
        long = dataset.sample(tokenizer=llm.get_tokenizer(), num_requests=batch, input_len=args.input_len,
                              output_len=args.output_len)
        short = [dataclasses.replace(r, expected_output_len=args.short_len) for r in long]  # same prompts
        t_long, t_short = seconds(long), seconds(short)
        rows.append({"label": args.label, "batch_size": batch,
                     "decode_tok_per_s": batch * (args.output_len - args.short_len) / (t_long - t_short),
                     "e2e_tok_per_s": batch * args.output_len / t_long})
        print(f"[{args.label}] batch {batch:>3}: {rows[-1]['decode_tok_per_s']:8.1f} decode tok/s, "
              f"{rows[-1]['e2e_tok_per_s']:8.1f} end to end", flush=True)

    old = json.load(open(args.out)) if os.path.isfile(args.out) else []
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(old + rows, f, indent=2)


if __name__ == "__main__":
    main()
