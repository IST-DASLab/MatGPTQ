"""Main accuracy table: methods x bitwidths on both models, heading and rows."""
import os, statistics as st, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from common import BITS, FAMS, cells, emit, num, ranks, runs_for

COLS = ["CSR", "GSM8K", "MMLU", "IFEval", "Avg"]
# printed columns, as extractors over one scores() list
GET = [lambda s: st.mean(s[:5]), lambda s: s[6], lambda s: s[5],
       lambda s: st.mean([s[7], s[8]]), C.avg4]
AVG = 4


def collect():
    out = []
    for bits in ("fp16",) + BITS:
        block = []
        src = [("Baseline", f"^{C.BASELINE}$")] if bits == "fp16" else FAMS
        for name, pat in src:
            cs = {k: cells(runs_for(pat, k, bits), k, bits, GET) for k in ("llama", "qwen")}
            if any(cs.values()):
                blank = ([None] * 5, [None] * 5, 0)
                block.append((name, cs["llama"] or blank, cs["qwen"] or blank))
        if block:
            out.append((16 if bits == "fp16" else bits, block))
    return out


def main():
    args = C.parse_args()
    g = " & ".join(COLS)
    L = [" & & \\multicolumn{5}{c}{Llama3.1-8B-Inst} & \\multicolumn{5}{c}{Qwen3-8B} \\\\",
         f"Bits & Method & {g} & {g} \\\\", "\\midrule"]

    for bits, block in collect():
        marks = [ranks(block, s, AVG, k) if bits != 16 else {}
                 for s, k in ((1, "llama"), (2, "qwen"))]
        if bits not in (16, BITS[0]):
            L.append("\\midrule \\midrule" if bits == 6 else "\\midrule")
        if bits != 16:
            L.append(f"\\multirow{{{len(block)}}}{{*}}{{{bits}}}")
        for j, (name, l, q) in enumerate(block):
            cs = [num(x, e, m.get(j, 0) if c == AVG else 0, args.std)
                  for side, m in zip((l, q), marks)
                  for c, (x, e) in enumerate(zip(side[0], side[1]))]
            if bits == 16:
                L.append(f"16 & {name} & " + " & ".join(cs) + " \\\\")
            else:
                L.append(f"{'' if j == 0 else ' '} & {name} & " + " & ".join(cs) + " \\\\")
    emit("\n".join(L), args)


if __name__ == "__main__":
    main()
