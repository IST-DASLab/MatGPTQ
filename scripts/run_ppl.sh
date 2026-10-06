#!/bin/bash

MODEL_ID="Qwen/Qwen3-8B"
QUANT_PATH=".weights/Qwen3-8B"  # Modify this path to point to your local folder
MASTER_BITWIDTH=8
UNIFORM_BITWIDTH=4

python eval_ppl.py \
    --model_name_or_path $MODEL_ID \
    --sequence_length 2048 \
    --eval_datasets wikitext2 \
    --method "matgptq" \
    --quant_weights_path $QUANT_PATH \
    --quant_master_bitwidth $MASTER_BITWIDTH \
    --quant_uniform_bitwidth $UNIFORM_BITWIDTH