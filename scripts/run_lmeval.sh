#!/bin/bash

MODEL_ID="meta-llama/Llama-3.1-8B-Instruct"
QUANT_PATH=".weights/Llama-3.1-8B-Instruct"  # Modify this path to point to your local folder
METHOD="matgptq"  # matgptq or gptq
MASTER_BITWIDTH=8
UNIFORM_BITWIDTH=4
RUN="$METHOD"  # names this run in the results tree; add a seed suffix for a calibration sweep
OUT="./results/$RUN/llama_$UNIFORM_BITWIDTH"  # <results>/<run>/<model>_<bits>/<group>/seed<N>.json

# common-sense reasoning: 0-shot, log-likelihood
python lmeval.py \
    --model hf \
    --model_args pretrained=$MODEL_ID,dtype=bfloat16 \
    --method "$METHOD" \
    --quant_master_bitwidth $MASTER_BITWIDTH \
    --quant_uniform_bitwidth $UNIFORM_BITWIDTH \
    --quant_weights_path $QUANT_PATH \
    --seed 1234 \
    --tasks arc_easy,arc_challenge,hellaswag,piqa,winogrande \
    --batch_size auto \
    --output_path $OUT/A

# generative, with the model's chat template
# For Qwen3, run "ifeval" here and "gsm8k" and "mmlu --num_fewshot 5" as two further calls
python lmeval.py \
    --model hf \
    --model_args pretrained=$MODEL_ID,dtype=bfloat16 \
    --method "$METHOD" \
    --quant_master_bitwidth $MASTER_BITWIDTH \
    --quant_uniform_bitwidth $UNIFORM_BITWIDTH \
    --quant_weights_path $QUANT_PATH \
    --seed 1234 \
    --tasks gsm8k_llama,mmlu_llama,ifeval \
    --batch_size auto \
    --apply_chat_template \
    --fewshot_as_multiturn \
    --output_path $OUT/B
