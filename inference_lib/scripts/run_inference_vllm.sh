#!/bin/bash
# Interactive chat with a MatGPTQ model through vLLM (/reset clears the history, /exit quits).
# SLICE picks the served bitwidth: 2, 3, 4, 6 or 8.

MODEL_ID="ISTA-DASLab/Llama-3.1-8B-Instruct-MatGPTQ"
SLICE=4

python inference_demo_vllm.py \
    --model $MODEL_ID \
    --slice $SLICE \
    --temperature 0.7 \
    --top-p 0.95 \
    --max-tokens 512
