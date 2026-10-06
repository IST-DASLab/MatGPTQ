"""Shared loader, method definitions and marking for the accuracy tables."""
import argparse, json, math, os, re, statistics as st

RESULTS = "results"          # set by parse_args()
SEED = 1234                  # the harness seed the tables report

ACC = ("acc_norm,none", "acc,none")
EM = ("exact_match,strict_match", "exact_match,strict-match", "exact_match,none")
# five common-sense tasks, MMLU, GSM8K, IFEval prompt- then instance-level strict
TASKS = {
    "llama": [("arc_challenge", ACC), ("arc_easy", ACC), ("hellaswag", ACC), ("piqa", ACC),
              ("winogrande", ("acc,none",)), ("mmlu_llama", EM), ("gsm8k_llama", EM),
              ("ifeval", ("prompt_level_strict_acc,none",)), ("ifeval", ("inst_level_strict_acc,none",))],
    "qwen": [("arc_challenge", ACC), ("arc_easy", ACC), ("hellaswag", ACC), ("piqa", ACC),
             ("winogrande", ("acc,none",)), ("mmlu", ("acc,none",)), ("gsm8k", EM),
             ("ifeval", ("prompt_level_strict_acc,none",)), ("ifeval", ("inst_level_strict_acc,none",))],
}
TITLE = {"llama": "Llama-3.1-8B-Instruct", "qwen": "Qwen3-8B"}
ORDER = [0, 1, 2, 3, 4, 6, 5, 7, 8]          # scores() order -> printed order
TASK_COLS = ["ARC-c", "ARC-e", "HellaSwag", "PIQA", "WinoG", "GSM8K", "MMLU", "IF-p", "IF-i"]
BITS = (8, 4, 3, 6)                          # interpolated 6-bit slice reads last
BASELINE = "base16"                          # the unquantized run

SUFFIX = r"(?:_s\d+)?"                       # calibration-seed suffix, e.g. gptq_s42
# one run family per method; both models live under the same run, as <run>/<model>_<bits>
FAMS = [
    ("GPTQ",        rf"^gptq{SUFFIX}$"),
    ("AP",          rf"^anyprec{SUFFIX}$"),
    ("AB",          rf"^anybcq{SUFFIX}$"),
    ("MatQuant",    rf"^matquant{SUFFIX}$"),
    ("MatGPTQ",     rf"^matgptq{SUFFIX}$"),
    # control: the dedicated 8-bit checkpoint served through MatGPTQ's own msb slicing
    ("GPTQ sliced", rf"^gptq_sliced{SUFFIX}$"),
]


def parse_args(extra=()):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results", help="directory of *_sweep_vllm result trees")
    p.add_argument("-o", "--out", default=None, help="also write <out>.tex (per model where applicable)")
    p.add_argument("--std", action="store_true", help="append each entry's standard deviation")
    for a, kw in extra:
        p.add_argument(a, **kw)
    args = p.parse_args()
    global RESULTS
    RESULTS = args.results
    return args


def runs():
    # one directory per quantized model
    return sorted(d for d in os.listdir(RESULTS) if os.path.isdir(f"{RESULTS}/{d}"))


def scores(run, key, bits):
    # the nine reported numbers for one model at one bitwidth, None if incomplete
    base = f"{RESULTS}/{run}/{key}_{bits}"
    res = {}
    for g in (sorted(os.listdir(base)) if os.path.isdir(base) else []):
        js = sorted(x for x in os.listdir(f"{base}/{g}") if x.endswith(".json")) \
             if os.path.isdir(f"{base}/{g}") else []
        f = next((x for x in js if str(SEED) in x), js[0] if js else None)
        if f:
            res.update(json.load(open(f"{base}/{g}/{f}"))["results"])
    out = [next((100 * res.get(t, {})[k] for k in prefs if k in res.get(t, {})), None)
           for t, prefs in TASKS[key]]
    return None if any(v is None for v in out) else out


def avg4(v):
    # CSR, GSM8K, MMLU and IFEval weighted equally; v is in scores() order
    return st.mean([st.mean(v[:5]), v[5], v[6], st.mean([v[7], v[8]])])


def bf16_avg(key):
    v = scores(BASELINE, key, "fp16")
    return avg4(v) if v else None


def runs_for(pat, key, bits):
    # every calibration seed of one method that completed at this bitwidth
    return [r for r in runs() if re.match(pat, r) and scores(r, key, bits)]


def cells(rs, key, bits, cols):
    # (means, sds, n) over the columns `cols` extracts
    S = [s for s in (scores(r, key, bits) for r in rs) if s]
    if not S:
        return None
    col = [[c(s) for s in S] for c in cols]
    return [st.mean(v) for v in col], [(st.stdev(v) if len(v) > 1 else None) for v in col], len(S)


# --- marking

TCRIT = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}


def welch(mu_a, se_a, df_a, mu_b, se_b, df_b):
    # is mu_a - mu_b inside a 95% Welch interval?
    va, vb = se_a * se_a, se_b * se_b
    se = math.sqrt(va + vb)
    if se < 1e-9:
        return abs(mu_a - mu_b) < 1e-9
    den = (va ** 2) / max(df_a, 1) + (vb ** 2) / max(df_b, 1)
    nu = (va + vb) ** 2 / den if den > 0 else 4.0
    return abs(mu_a - mu_b) <= TCRIT.get(max(1, min(10, round(nu))), 2.20) * se


def ranks(block, side, col, key):
    # {row: 1 best | 2 full recovery | 3 both}. Standard error is sigma/sqrt(n) over the n seeds
    # averaged; a single-seed row has no spread of its own and borrows the pooled sigma
    pool = [(r[side][1][col], r[side][2] - 1) for r in block
            if r[side][1][col] is not None and r[side][2] > 1]
    pdf = sum(d for _, d in pool)
    psd = math.sqrt(sum(d * s * s for s, d in pool) / pdf) if pool else None
    vals = []
    for i, r in enumerate(block):
        mu, sd, n = r[side][0][col], r[side][1][col], r[side][2]
        if mu is None:
            continue
        if sd is None:
            if psd is not None:
                vals.append((i, mu, psd, pdf))
        else:
            vals.append((i, mu, sd / math.sqrt(n), n - 1))
    if len(vals) < 2:
        return {}
    _, mu_max, se_max, df_max = max(vals, key=lambda t: t[1])
    ref, out = bf16_avg(key), {}
    for i, mu, se, df in vals:
        r = 1 if welch(mu_max, se_max, df_max, mu, se, df) else 0
        if ref is not None and (ref - mu) <= TCRIT.get(max(1, min(10, df)), 2.20) * se:
            r = 3 if r else 2
        if r:
            out[i] = r
    return out


# --- rendering

def num(x, sd, mark, std):
    # one cell; mark 1 = bold, 2 = underline, 3 = both
    if x is None:
        return "--"
    if std and sd is not None:
        return {1: f"$\\mathbf{{{x:.2f}}}_{{{sd:.2f}}}$", 2: f"$\\underline{{{x:.2f}}}_{{{sd:.2f}}}$",
                3: f"$\\underline{{\\mathbf{{{x:.2f}}}}}_{{{sd:.2f}}}$"}.get(mark, f"${x:.2f}_{{{sd:.2f}}}$")
    v = f"{x:.2f}"
    return {1: f"\\textbf{{{v}}}", 2: f"\\underline{{{v}}}", 3: f"\\underline{{\\textbf{{{v}}}}}"}.get(mark, v)


def emit(text, args, suffix=""):
    print(text + ("\n" if suffix else ""))
    if args.out:
        open(f"{args.out}{suffix}.tex", "w").write(text + "\n")
