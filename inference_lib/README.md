# Efficient MatGPTQ Inference Kernel 

We implement a CUDA kernel that serves the nested bit-widths 2, 3, 4, 6 and 8 from a single packed model, dequantizing the weights on the fly. It targets low-batch latency, uses only `mma.sync`, `cp.async` and `ldmatrix`, and therefore runs on Ampere, Ada and Hopper. It could be extended for Hopper-specific features, similarly to how Marlin (Frantar et al., 2024) was extended to Machete (Wilkinson, 2024) for Hopper. Given dequantized weights $W_D$ and FP16 or BF16 inputs $\mathbf{X} \in \mathbb{R}^{b \times d_{in}}$, it computes $\mathbf{Y} = \mathbf{X} W_D$, accumulating in FP32.

The implementation has three main components: First, we utilize the `mma.sync.m16n8k16` tensor-core instruction for computation. Since the batch $b$ is small, we compute $\mathbf{Y} = (W_D^\top \mathbf{X}^\top)^\top$ internally, so that the weights fill the 16-row operand and the tokens the 8-column operand, while the layer keeps the `torch.nn.Linear` interface.

Second, we implement a batched conversion mechanism from quantized weights into their 16-bit form by assembling the weights into groups of 4 bits using the conversion techniques presented in Kim et al. (2022). In the 4-bit regime, we can directly apply their 4-bit conversion intrinsics. However, to support batched conversion for all five bit-widths at no additional storage cost, we split the codes into five bit-plane buffers holding bits 1-2, 3, 4, 5-6 and 7-8, counting from the most significant bit. Serving $r$ bits therefore reads exactly $r$ bits per weight, and one stored model can switch bit-width at run time. Offline, the weights are permuted into the tensor-core register layout. This layout supports two deployment modes: loading only the first $r$ bits to serve an exact $r$-bit model with the memory footprint of a dedicated $r$-bit model, or keeping the full $c$-bit model resident and changing the bit-width dynamically during decoding, as suggested by Chen et al. (2025).

Third, we use two kernels depending on the batch size. Since inference is memory-bandwidth bound for $b \le 4$, we use a direct-load kernel for streaming weights directly from memory while reading activations from L2, avoiding shared-memory staging and synchronization. For larger $b$, we use a batched kernel that reuses each dequantized weight fragment across $T \in \lbrace 8, 16, 32, 64 \rbrace$ tokens, stages activations with double-buffered `cp.async`, and selects tile size and reduction split per layer shape, batch size, and bit-width via the CUDA occupancy API.

## Installation

To install the kernel run the following command (from the root directory):

```bash
uv pip install --no-build-isolation -e . 
```


## Running Tests

To verify correctness of the kernel, run:

```bash
pytest test_matgptq_matmul.py
```

This should validate the kernel for float16 and bfloat16, all supported bitwidths (2, 3, 4, 6, 8) for a variety of input dimensions.

## Running Benchmarks

### Kernel Benchmark

To measure latency of the kernels as reported use:

```bash
python bench_kernel_latency.py --out results/latency
# optional, AnyBCQ's batch-1 kernel (run with AnyBCQ's venv): bench_anybcq_latency.py --out results/latency
python ../paper/plot_kernel_latency.py results/latency
```

The results can be seen below:

<div class="row"><center>
  <div class="column">
    <img src="assets/kernel_speedup.svg" alt="Speed-Up" style="width:100%">
  </div>
 </center>
</div>
</br>
<div class="row"><center>
  <div class="column">
    <img src="assets/kernel_latency.svg" alt="Latency" style="width:100%">
  </div>
  <em>Benchmark results comparison across eight Llama-3.1-8B/70B layer shapes with torch.matmul as the baseline, next to Marlin and AnyBCQ (speed-up on top, latency below). Our kernels achieve speedups between 2x and 7.1x in the memory-bound regime. We evaluated on an RTX A6000 with group size 128.</em>
 </center>
</div>

### End-to-End Benchmarks

To run end-to-end benchmarks using the transformer library use `bench_e2e_transformers.py`. Use the respective model and adapt the slice bit-widths as needed.

```bash
python bench_e2e_transformers.py \
    --backend fp16 \
    --backend matgptq \
    --model $MODEL_ID \
    --matgptq-weights $QUANT_PATH \
    --bitwidths 2 3 4 6 8 \
    --config 32:128 \
    --out results/e2e.json
```

To evaluate vLLM throughput, we integrated `vllm_matgptq.py` into vLLM and run the following benchmark commands. Adapt the bit-width (`SLICE_LEVEL`) and batch-sizes (`--batch-sizes`) as needed:

```bash
python bench_e2e_vllm.py \
    --model $BASE_MODEL_ID \
    --label vllm-fp16 \
    --batch-sizes 1 2 4 8 16 32 64 \
    --out results/vllm.json
SLICE_LEVEL=4 python bench_e2e_vllm.py \
    --model $MODEL_ID \
    --label vllm-matgptq-4bit \
    --batch-sizes 1 2 4 8 16 32 64 \
    --out results/vllm.json
python ../paper/plot_e2e_vllm.py results/vllm.json
```

Results can be seen below:

<div class="row">
<center>
    <img src="assets/vllm_speedups.svg" alt="Speed-Up vLLM" style="width:100%">
    <em>End-to-end speedups in vLLM (Kwon et al., 2023) for Llama-3.1-8B-Instruct. Our kernels achieve speedups between 1.7x and 3.6x in the memory-bound regime. We evaluated on an RTX A6000 using Prompt/Decode 32/128</em>
</center>
</div>

### Generating the Plots

The plotting scripts are in `paper/`. Each one writes `<name>.pdf` and `<name>.svg` to `paper/figures/` (or to `--out DIR`):

```bash
python ../paper/plot_kernel_latency.py results/latency        # speedup, speedup_absolute
python ../paper/plot_e2e_transformers.py results/e2e.json      # e2e_speedup_compile_p{P}_d{D}, e2e_tokps_compile_p{P}_d{D}
python ../paper/plot_e2e_vllm.py results/vllm.json             # vllm_batch_speedup, vllm_batch_tokps
python ../paper/plot_slicing.py                                # slicing_mapping, slicing_rms_sym (no input needed)
```

`plot_kernel_latency.py` takes several directories (e.g. a MatGPTQ/Marlin run and an AnyBCQ run), and `plot_e2e_vllm.py --metric e2e` plots whole requests instead of the decode loop. The figures in this README were generated with:

```bash
python ../paper/plot_kernel_latency.py results/latency results/anybcq
python ../paper/plot_e2e_vllm.py results/vllm_batch/vllm_batch.json
cp ../paper/figures/speedup.svg assets/kernel_speedup.svg
cp ../paper/figures/speedup_absolute.svg assets/kernel_latency.svg
cp ../paper/figures/vllm_batch_speedup.svg assets/vllm_speedups.svg
```


## Deployment

To deploy MatGPTQ models into various environment, you can use MatGPTQ with our vLLM plugin as followed (more information [here](https://docs.vllm.ai/en/latest/features/quantization/)). We recommend to use a clean and new environment (tested with vllm>=0.14.0):

```python
import vllm_matgptq
from vllm import LLM

llm = LLM(model="ISTA-DASLab/Llama-3.1-8B-Instruct-MatGPTQ", quantization="matgptq_quant")
```

The served bit-width is set with the `SLICE_LEVEL` environment variable (2, 3, 4, 6 or 8). See `inference_demo_vllm.py` as an example on how to implement it (an interactive chat). To run the model see `scripts/run_inference_vllm.sh` for an example.

```bash
bash scripts/run_inference_vllm.sh
```

### Transformers

Furthermore, we provide a integration in Transformers. See `inference_demo_transformers.py` as an example on how to implement it. To run the model via transformers library see `scripts/run_inference_transformers.sh` for an example.

```bash
bash scripts/run_inference_transformers.sh
```
