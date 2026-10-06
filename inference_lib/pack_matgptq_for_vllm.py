#!/usr/bin/env python
"""Pack a MatGPTQ checkpoint into ONE 8-bit master model directory for vLLM.

Unlike the plain-GPTQ path (which bakes a dense tensor per bitwidth), MatGPTQ
stores a single 8-bit master code per weight; every lower precision is a prefix of
it. So the packed directory holds the master codes plus the shared per-group
(scale, zero) and the act_order permutation, and the serving bitwidth is chosen at
load time by the vLLM plugin via the SLICE_LEVEL environment variable.

Tensor names follow the plugin's `create_weights`: .qweight / .q_coeff / .zero / .perm

usage:
  python inference_lib/pack_matgptq_for_vllm.py --base Qwen/Qwen3-8B \
      --quantized .weights_matgptq_sweep/Qwen3-8B --out .packed_vllm/matgptq_qwen
"""
import argparse
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer


def base_snapshot(model_id: str) -> str:
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download

    return snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--quantized", required=True, help="dir with <layer>/data.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--group_size", type=int, default=128)
    ap.add_argument("--master_bitwidth", type=int, default=8)
    ap.add_argument("--default_slice", type=int, default=8,
                    help="bitwidth recorded in the config; SLICE_LEVEL overrides at load")
    args = ap.parse_args()

    src = base_snapshot(args.base)
    os.makedirs(args.out, exist_ok=True)

    quantized = {}
    for name in sorted(os.listdir(args.quantized)):
        f = os.path.join(args.quantized, name, "data.pt")
        if os.path.isfile(f):
            quantized[name] = f
    if not quantized:
        raise SystemExit(f"no data.pt found under {args.quantized}")
    print(f"{len(quantized)} quantized layers")

    index_path = os.path.join(src, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        shards = sorted({v for v in json.load(open(index_path))["weight_map"].values()})
    else:
        shards = ["model.safetensors"]

    weight_map, used = {}, set()
    for shard in shards:
        tensors = load_file(os.path.join(src, shard))
        out = {}
        n = 0
        for key, val in tensors.items():
            layer = key[: -len(".weight")] if key.endswith(".weight") else None
            if layer is not None and layer in quantized:
                d = torch.load(quantized[layer], map_location="cpu")
                perm = d.get("perm")
                if perm is None:
                    perm = torch.arange(d["qweight"].shape[1])
                out[f"{layer}.qweight"] = d["qweight"].to(torch.uint8).contiguous()
                out[f"{layer}.q_coeff"] = d["scale"].to(torch.float16).contiguous()
                out[f"{layer}.zero"] = d["zero"].to(torch.float16).contiguous()
                out[f"{layer}.perm"] = perm.to(torch.int32).contiguous()
                used.add(layer)
                n += 1
                continue
            out[key] = val
        for k in out:
            weight_map[k] = shard
        save_file(out, os.path.join(args.out, shard), metadata={"format": "pt"})
        print(f"  {shard}: {n} layers packed")
        del tensors, out

    missing = set(quantized) - used
    if missing:
        raise SystemExit(f"{len(missing)} quantized layers never matched a base tensor, "
                         f"e.g. {sorted(missing)[:3]}")

    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)

    cfg = AutoConfig.from_pretrained(src, trust_remote_code=True)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    cfg.quantization_config = {
        "quant_method": "matgptq_quant",
        "group_size": args.group_size,
        "master_bitwidth": args.master_bitwidth,
        "inference_uniform_bitwidth": args.default_slice,
        "modules_to_not_convert": ["lm_head", "norm"],
    }
    cfg.save_pretrained(args.out)
    for extra in ("generation_config.json",):
        p = os.path.join(src, extra)
        if os.path.isfile(p):
            shutil.copy(p, os.path.join(args.out, extra))
    try:
        AutoTokenizer.from_pretrained(args.base, trust_remote_code=True).save_pretrained(args.out)
    except Exception as e:
        print(f"  tokenizer not saved: {e}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
