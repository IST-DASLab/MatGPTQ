"""Interactive chat with a MatGPTQ model in vLLM; /reset clears the history, /exit quits."""
import argparse
import os
import sys

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # flashinfer's sampler compiles at first use: needs nvcc


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="packed model directory or HF id")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--slice", type=int, default=None,
                        help="served bitwidth: 2, 3, 4, 6 or 8 (default: SLICE_LEVEL, then the config)")
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-util", type=float, default=0.85)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--system", default=None, help="optional system prompt")
    parser.add_argument("--think", action="store_true", help="leave Qwen3 thinking mode on (off by default)")
    args = parser.parse_args()

    if args.slice is not None:
        os.environ["SLICE_LEVEL"] = str(args.slice)  # the plugin reads it when the model loads
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vllm_matgptq  # noqa: F401  registers "matgptq_quant", served by the kernel

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, tokenizer=args.tokenizer, dtype=args.dtype, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_util)
    sampling = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens)

    system = [{"role": "system", "content": args.system}] if args.system else []
    history = list(system)
    print("\nchat ready - /reset clears the history, /exit (or Ctrl-D) quits\n")
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user == "/exit":
            break
        if user == "/reset":
            history = list(system)
            print("(history cleared)")
            continue
        if not user:
            continue
        history.append({"role": "user", "content": user})
        out = llm.chat(history, sampling, use_tqdm=False, chat_template_kwargs={"enable_thinking": args.think})
        reply = out[0].outputs[0].text.strip()
        history.append({"role": "assistant", "content": reply})
        print(f"\nmodel> {reply}\n")


if __name__ == "__main__":
    main()
