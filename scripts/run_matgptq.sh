#!/bin/bash

MODEL_ID="meta-llama/Llama-3.1-8B-Instruct"

SEQUENCE_LENGTH=2048
CALIB_DATA="fineweb_edu"

NUM_TOKENS=1048576
BITS_LIST="3 4 8"
BITS_WEIGHTS="1 2 4"  # one weight per bitwidth, in the order of BITS_LIST
MASTER_BITWIDTH=8
GROUP_SIZE=128
SEED=0  # seeds the calibration draw; the paper reports 0, 42, 1024, 2026 and 9999

SAVE_DIR=".weights"  # Modify this path to point to your local folder

# For Qwen models, the pre_block_modules should be "model.embed_tokens"
torchrun --nnodes=1 --nproc-per-node=1 --master_port 29500 quant.py \
    --model_name_or_path $MODEL_ID \
    --quantizable_modules '.*layers.*((q|k|v|o|gate|up|down)_proj)$' \
    --pre_block_modules model.embed_tokens model.rotary_emb \
    --block_modules model.layers \
    --post_block_modules model.norm lm_head \
    \
    --calibration_data $CALIB_DATA \
    --calibration_tokens $NUM_TOKENS \
    --calibration_sequence_length $SEQUENCE_LENGTH \
    \
    --method matgptq \
    --master_bitwidth $MASTER_BITWIDTH \
    --bitwidth_options $BITS_LIST \
    --bitwidth_weights $BITS_WEIGHTS \
    --group_size $GROUP_SIZE \
    --perchannel \
    --act_order \
    --scale_search \
    \
    --seed $SEED \
    \
    --verbose \
    \
    --dtype float16 \
    --attn_implementation sdpa \
    \
    --save_dir $SAVE_DIR
