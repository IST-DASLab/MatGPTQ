# Paper figures and tables

## Figures: kernel performance and slicing

Each script writes `<name>.pdf` and `<name>.svg` to `paper/figures/` (override with
`--out DIR`), the names the paper includes as `figures/<name>.pdf`. Run from the
repository root. The data comes from the benchmarks in `inference_lib/` (see its README,
"Running Benchmarks"); the input formats are below.

| Script | Input | Writes |
| --- | --- | --- |
| `plot_kernel_latency.py` | directories of latency CSVs from `bench_kernel_latency.py` and `bench_anybcq_latency.py` | `speedup`, `speedup_absolute` |
| `plot_e2e_transformers.py` | JSON from `bench_e2e_transformers.py` | `e2e_speedup_compile_p{P}_d{D}`, `e2e_tokps_compile_p{P}_d{D}` per prompt/decode shape |
| `plot_e2e_vllm.py` | JSON from `bench_e2e_vllm.py` | `vllm_batch_speedup`, `vllm_batch_tokps` |
| `plot_slicing.py` | none (synthetic Gaussian weights) | `slicing_mapping`, `slicing_rms_sym` |

The paper's figures, from one benchmark run per family under `inference_lib/results`:

```bash
R=inference_lib/results
python paper/plot_kernel_latency.py $R/latency $R/marlin $R/anybcq
python paper/plot_e2e_transformers.py $R/e2e_tokens/llama31_e2e_bf16_compile.json
python paper/plot_e2e_vllm.py $R/vllm_batch/vllm_batch.json
python paper/plot_slicing.py
```

## Input formats

**Latency CSVs**, one per layer shape (M output, N input features) and kernel family:

| File | Columns | Written by |
| --- | --- | --- |
| `matgptq-latency_M{M}_N{N}_gs{G}_{dtype}.csv` | `batch_size`, `torch (ms)`, `2-bit (ms)` … `8-bit (ms)` | `bench_kernel_latency.py` |
| `marlin-latency_M{M}_N{N}_gs{G}_{dtype}.csv` | `batch_size`, `torch_dq (ms)`, `marlin (ms)`, `marlin_w8a16 (ms)` | `bench_kernel_latency.py` |
| `anybcq-latency_M{M}_N{N}_gs{G}_{dtype}.csv` | as MatGPTQ, batch 1 only | `bench_anybcq_latency.py` |

Every speedup is taken against the fp16 column of its own file; Marlin and AnyBCQ are
drawn when present.

**Transformers JSON** (`bench_e2e_transformers.py --config P:D ... --out FILE`):

```json
{"args": {"configs": ["32:128", "256:1024"], "dtype": "bfloat16", "compile": true},
 "results": [{"backend": "fp16 | anybcq | matgptq", "bitwidth": 4, "prompt_tokens": 32,
              "decode_tokens": 128, "e2e_tok_per_s": 42.0, "decode_tok_per_s": 42.4}]}
```

**vLLM JSON** (`bench_e2e_vllm.py --label LABEL --out FILE`, one engine per run, appended):

```json
[{"label": "vllm-fp16", "batch_size": 1, "decode_tok_per_s": 43.6, "e2e_tok_per_s": 43.5}]
```

Labels: `vllm-fp16`, `vllm-matgptq-{bits}bit` and any label containing `marlin`. The plot
draws `decode_tok_per_s` (the decode loop alone, as in the paper) or, with `--metric e2e`,
`e2e_tok_per_s` (whole requests, prefill included); the runs here hold decode only.

## Tables (`paper/tables/`)

Each script prints a LaTeX heading and rows -- no caption, label or `tabular` -- so the output drops
into the paper's own table environment. `--results DIR` expects:

```
<results>/<run>/<llama|qwen>_<bits>/<group>/seed<N>.json
```

one directory per run, i.e. per quantized model: `gptq`, `anyprec`, `anybcq`, `matquant`,
`matgptq`, `gptq_sliced`, `base16`, each with a `_s<seed>` suffix per calibration seed
(`gptq_s42`), and `matgptq_<lambda>` for the ablation (`matgptq_1-2-4`). `<group>` is a task group
as written by `scripts/run_lmeval_vllm.sh`. `common.py` maps run names to table rows.

| Script | Generates | Command |
| --- | --- | --- |
| `main_table.py` | methods x 8/6/4/3 bits, both models: CSR, GSM8K, MMLU, IFEval and their average | `python paper/tables/main_table.py --results results -o main` |
| `appendix_tables.py` | the same rows per task, one table per model | `python paper/tables/appendix_tables.py --results results --std -o app` |
| `ablation_table.py` | the eight $\lambda$ weightings per task, one table per model | `python paper/tables/ablation_table.py --results results -o ablation` |

Entries are means over a run's calibration seeds; `--std` appends the standard deviation and `-o`
writes the `.tex` (`<prefix>_<model>.tex` for the per-model tables). `Avg` weights CSR, GSM8K, MMLU
and IFEval equally; bold marks the top methods within variance and underline full recovery, by a
95% Welch interval.
