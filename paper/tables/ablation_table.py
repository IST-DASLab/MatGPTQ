"""Lambda ablation tables, one per model: heading and rows."""
import os, re, statistics as st, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from common import BITS, ORDER, SUFFIX, avg4, emit, num, runs_for, scores

# 3-bit-heavy to 8-bit-heavy
DEFAULT = ["8-1-1", "4-2-1", "4-4-1", "1-1-1", "1-1.5-4", "1-2-4", "1-4-4", "1-1-8"]
COLS = ["ARC-c", "ARC-e", "HellaS", "PIQA", "WinoG", "GSM8K", "MMLU", "IF-p", "IF-i", "All"]


def row(cfg, key, bits):
    S = [v for v in (scores(r, key, bits) for r in runs_for(rf"^matgptq_{re.escape(cfg)}{SUFFIX}$", key, bits)) if v]
    if not S:
        return None
    m = [st.mean([s[i] for s in S]) for i in range(9)]
    return [m[i] for i in ORDER] + [avg4(m)]


def table(key, cfgs):
    L = [" & ".join(["Bits", "$\\lambda$"] + COLS) + " \\\\", "\\midrule"]
    lam = lambda c: "(" + ", ".join(c.split("-")) + ")"
    for bits in BITS:
        rows = [(c, v) for c in cfgs for v in (row(c, key, bits),) if v]
        if not rows:
            continue
        if bits != BITS[0]:
            L.append("\\midrule \\midrule" if bits == 6 else "\\midrule")
        for j, (c, v) in enumerate(rows):
            lead = "\\multirow{%d}{*}{%d}" % (len(rows), bits) if j == 0 else ""
            L.append(f"{lead} & {lam(c)} & " + " & ".join(num(x, None, 0, False) for x in v) + " \\\\")
    return "\n".join(L)


if __name__ == "__main__":
    args = C.parse_args([("--configs", dict(default=",".join(DEFAULT), help="comma-separated weightings"))])
    for key in ("llama", "qwen"):
        emit(table(key, args.configs.split(",")), args, f"_{key}")
