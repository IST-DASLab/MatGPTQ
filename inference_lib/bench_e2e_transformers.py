"""End-to-end throughput in transformers at batch 1: the dense model, MatGPTQ and AnyBCQ."""
import argparse
import gc
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # matgptq_cuda
from matgptq_cuda.matgptq_linear import MatGPTQLinear  # noqa: E402

torch.autograd.set_grad_enabled(False)

PROMPT = ("The history of the Roman Empire is a story of expansion, administration and decline: from the "
          "principate of Augustus through the crises of the third century to the reforms of Diocletian and "
          "Constantine, its armies, its roads and its law shaped the Mediterranean world for five centuries. ")


def from_pretrained(cls, path, dtype):
    try:
        return cls.from_pretrained(path, dtype=dtype)
    except TypeError:  # transformers < 5
        return cls.from_pretrained(path, torch_dtype=dtype)


class MatGPTQLayer(torch.nn.Module):
    """The kernel linear (which applies the per-group zeros), plus the act_order
    permutation it leaves out, as the vLLM plugin does."""

    def __init__(self, data, dtype, group_size, bias):
        super().__init__()
        scale = data["scale"].to(dtype).cuda()
        zero, perm = data.get("zero"), data.get("perm")
        if zero is not None and bool((zero == 128).all()):
            zero = None  # symmetric: the kernel's own path
        # all 8 bit planes of the master; setting .bitwidth serves any narrower slice
        self.kernel = MatGPTQLinear(data["qweight"].to(torch.uint8), scale, 8, group_size,
                                    None if zero is None else zero.cuda())
        self.perm = None
        if perm is not None and not torch.equal(perm.cpu(), torch.arange(len(perm))):
            self.perm = perm.long().cuda()
        self.bias = bias

    def forward(self, x):
        x2 = x.reshape(-1, x.shape[-1])
        if self.perm is not None:
            x2 = x2[:, self.perm]
        y = self.kernel(x2).view(*x.shape[:-1], -1)
        return y if self.bias is None else y + self.bias


def build(backend, args, dtype):
    """-> (model, tokenizer, dtype it runs in, function selecting a bitwidth)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if backend == "anybcq":
        from anybcq.inference.AnyBCQForCausalLM import AnyBCQForCausalLM

        tokenizer = AutoTokenizer.from_pretrained(args.anybcq_checkpoint)
        config = AutoConfig.from_pretrained(args.anybcq_checkpoint, trust_remote_code=True)
        # a 3to8 checkpoint also ships the 2-bit planes; the seed precision exposes them
        config.anybcq["seed_precision"] = min(args.bitwidths)
        config.vocab_size = len(tokenizer)
        wrapper = AnyBCQForCausalLM(model_path=args.anybcq_checkpoint, config=config, precisions=None,
                                    new_vocab_size=len(tokenizer)).eval().cuda()
        return wrapper.model, tokenizer, torch.float16, wrapper.set_precision

    model = from_pretrained(AutoModelForCausalLM, args.model, dtype).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if backend == "fp16":
        return model, tokenizer, dtype, lambda bits: None

    layers = []
    for name in sorted(os.listdir(args.matgptq_weights)):
        *parent, attr = name.split(".")
        parent = model.get_submodule(".".join(parent))
        data = torch.load(os.path.join(args.matgptq_weights, name, "data.pt"), weights_only=True)
        layer = MatGPTQLayer(data, dtype, args.group_size, getattr(parent, attr).bias)
        setattr(parent, attr, layer)  # frees the dense weight
        layers.append(layer)
    torch.cuda.empty_cache()

    def set_bitwidth(bits):
        for layer in layers:
            layer.kernel.bitwidth = bits
    return model, tokenizer, dtype, set_bitwidth


def static_cache(config, max_cache_len, dtype):
    from transformers import StaticCache

    for size in ({"max_batch_size": 1}, {"batch_size": 1}, {}):  # the keyword moved across versions
        try:
            return StaticCache(config=config, max_cache_len=max_cache_len, device="cuda", dtype=dtype, **size)
        except TypeError:
            continue
    raise RuntimeError("cannot construct a StaticCache with this transformers version")


def prompt_ids(tokenizer, n_tokens):
    """Exactly n_tokens of ordinary prose, so the prompt length is a controlled variable."""
    ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    while ids.shape[1] < n_tokens:
        ids = torch.cat([ids, tokenizer(PROMPT, return_tensors="pt", add_special_tokens=False).input_ids], 1)
    return ids[:, :n_tokens].cuda()


def forward(model, ids, cache_position, cache):
    out = model(input_ids=ids, past_key_values=cache, cache_position=cache_position, use_cache=True,
                return_dict=True)
    return out.logits[:, -1:].argmax(-1)


def prefill_step(model, ids, cache_position, cache):  # its own code object: its own dynamo cache
    return forward(model, ids, cache_position, cache)


def decode_step(model, ids, cache_position, cache):
    return forward(model, ids, cache_position, cache)


def request_times(model, input_ids, decode_tokens, reps, dtype):
    """(prefill seconds, decode seconds) of `reps` requests, plus the compile mode that held.

    fullgraph is tried first; a backend dynamo cannot trace in one graph (AnyBCQ) falls back
    to graph breaks, which is recorded because it costs that backend its CUDA graphs."""
    import torch._dynamo

    torch._dynamo.config.capture_scalar_outputs = True
    # graph-broken backends compile one frame per decoder layer, guarded on its index: let all specialise
    torch._dynamo.config.recompile_limit = 256
    torch._dynamo.config.accumulated_recompile_limit = 4096
    seq_len = input_ids.shape[1]
    cache = static_cache(model.config, seq_len + decode_tokens + 8, dtype)
    prefill_pos = torch.arange(seq_len, device="cuda")
    pos = torch.tensor([seq_len], device="cuda", dtype=torch.long)
    token = torch.zeros(1, 1, dtype=torch.long, device="cuda")
    # the decode output lives in the cudagraph pool and is overwritten by the next replay,
    # so it is copied into our own buffer, which the next step reads
    mark = torch.compiler.cudagraph_mark_step_begin

    def compile_both(fullgraph):
        torch._dynamo.reset()  # a new bitwidth or backend: start from fresh guards
        return (torch.compile(prefill_step, fullgraph=fullgraph, dynamic=True),
                torch.compile(decode_step, fullgraph=fullgraph, dynamic=False, mode="reduce-overhead"))

    def request(prefill, decode):
        cache.reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mark()
        token.copy_(prefill(model, input_ids, prefill_pos, cache))
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        pos.fill_(seq_len)
        for _ in range(decode_tokens):
            mark()
            token.copy_(decode(model, token, pos, cache))
            pos.add_(1)
        torch.cuda.synchronize()
        return t1 - t0, time.perf_counter() - t1

    compile_mode = "fullgraph"
    prefill, decode = compile_both(True)
    try:
        request(prefill, decode)
    except Exception as exc:  # noqa: BLE001
        print(f"    fullgraph failed ({type(exc).__name__}); allowing graph breaks", flush=True)
        compile_mode = "graph-breaks"
        prefill, decode = compile_both(False)
        request(prefill, decode)
    request(prefill, decode)  # cudagraph trees settle after a couple of full passes
    runs = [request(prefill, decode) for _ in range(reps)]
    del prefill, decode, cache
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    return runs, compile_mode


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", action="append", dest="backends", choices=["fp16", "matgptq", "anybcq"],
                   required=True, help="repeat to run several in one process")
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--matgptq-weights")
    p.add_argument("--anybcq-checkpoint")
    p.add_argument("--bitwidths", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16",
                   help="the dense model and MatGPTQ; AnyBCQ always runs fp16")
    p.add_argument("--config", action="append", dest="configs", required=True, metavar="PROMPT:DECODE",
                   help="request shape, e.g. 32:128; repeatable")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--out", required=True, help="JSON file to write")
    args = p.parse_args()
    for backend, flag in (("matgptq", "matgptq_weights"), ("anybcq", "anybcq_checkpoint")):
        if backend in args.backends and not getattr(args, flag):
            p.error(f"--backend {backend} needs --{flag.replace('_', '-')}")

    results = []
    for backend in args.backends:
        model, tokenizer, dtype, set_bitwidth = build(backend, args, getattr(torch, args.dtype))
        for bits in [None] if backend == "fp16" else args.bitwidths:
            set_bitwidth(bits)
            for config in args.configs:
                plen, dlen = map(int, config.split(":"))
                runs, compile_mode = request_times(model, prompt_ids(tokenizer, plen), dlen, args.reps, dtype)
                prefill = statistics.median(r[0] for r in runs)
                decode = statistics.median(r[1] for r in runs)
                total = statistics.median(r[0] + r[1] for r in runs)
                results.append({"backend": backend, "bitwidth": bits, "dtype": str(dtype).split(".")[-1],
                                "compile_mode": compile_mode, "prompt_tokens": plen, "decode_tokens": dlen,
                                "prefill_ms": 1000 * prefill, "e2e_tok_per_s": dlen / total,
                                "decode_tok_per_s": dlen / decode, "runs": runs})
                print(f"[{backend}{'' if bits is None else f' {bits}-bit'}] {plen}/{dlen} ({compile_mode}): "
                      f"{dlen / total:7.2f} tok/s end to end, {dlen / decode:7.2f} decode, "
                      f"prefill {1000 * prefill:.1f} ms", flush=True)
        del model, set_bitwidth
        gc.collect()
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"args": {**vars(args), "compile": True}, "results": results}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
