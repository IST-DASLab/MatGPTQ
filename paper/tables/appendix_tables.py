"""Per-task appendix tables, one per model: heading and rows."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from common import BITS, FAMS, ORDER, TASK_COLS, cells, emit, num, runs_for, scores

GET = [(lambda i: lambda s: s[i])(i) for i in ORDER]


def table(key, args):
    bf = scores(C.BASELINE, key, "fp16")
    L = [" & ".join(["Bitwidth", "Method"] + TASK_COLS) + " \\\\", "\\midrule",
         "16 & & " + " & ".join(f"{bf[i]:.2f}" for i in ORDER) + " \\\\", "\\midrule"]
    for bits in BITS:
        rows = [(n, c) for n, p in FAMS for c in (cells(runs_for(p, key, bits), key, bits, GET),) if c]
        if not rows:
            continue
        if bits != BITS[0]:
            L.append("\\midrule \\midrule" if bits == 6 else "\\midrule")
        for j, (name, c) in enumerate(rows):
            lead = "\\multirow{%d}{*}{%d}" % (len(rows), bits) if j == 0 else ""
            L.append(f"{lead} & {name} & "
                     + " & ".join(num(x, e, 0, args.std) for x, e in zip(c[0], c[1])) + " \\\\")
    return "\n".join(L)


if __name__ == "__main__":
    args = C.parse_args()
    for key in ("llama", "qwen"):
        emit(table(key, args), args, f"_{key}")
