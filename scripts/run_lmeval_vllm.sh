#!/bin/bash

MODEL_PATH="ISTA-DASLab/Llama-3.1-8B-Instruct-MatGPTQ"  # or the directory of a model you packed
SLICE_LEVEL=4  # served bitwidth: 2, 3, 4, 6 or 8
RUN="matgptq"  # names this run in the results tree; add a seed suffix for a calibration sweep
OUT="./results/$RUN/llama_$SLICE_LEVEL"  # <results>/<run>/<model>_<bits>/<group>/seed<N>.json

# For Qwen3, append ",enable_thinking=False" so the generative tasks are scored on the answer
MODEL_ARGS="pretrained=
$MODEL_PATH,dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.85,attention_backend=FLASH_ATTN"

# VLLM_ENABLE_V1_MULTIPROCESSING=0 is required: the plugin registers "matgptq_quant" in this
# process only, so vLLM's engine has to stay in it
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_FLASHINFER_SAMPLER=0

# common-sense reasoning: 0-shot, log-likelihood
SLICE_LEVEL=$SLICE_LEVEL python lmeval_vllm.py \
    --model vllm \
    --model_args $MODEL_ARGS \
    --seed 1234 \
    --tasks arc_easy,arc_challenge,hellaswag,piqa,winogrande \
    --batch_size auto \
    --output_path $OUT/A

# generative, with the model's chat template
# For Qwen3, run "ifeval" here and "gsm8k" and "mmlu --num_fewshot 5" as two further calls
SLICE_LEVEL=$SLICE_LEVEL python lmeval_vllm.py \
    --model vllm \
    --model_args $MODEL_ARGS \
    --seed 1234 \
    --tasks gsm8k_llama,mmlu_llama,ifeval \
    --batch_size auto \
    --apply_chat_template \
    --fewshot_as_multiturn \
    --output_path $OUT/B
