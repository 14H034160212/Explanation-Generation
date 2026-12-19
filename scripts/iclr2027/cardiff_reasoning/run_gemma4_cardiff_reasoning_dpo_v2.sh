#!/bin/bash
# v2: conservative reasoning-DPO — strong KL (beta 0.5) + fewer epochs to prevent
# the length/verbosity drift seen in v1 (194w vs SFT 61w). Same 112 length-matched pairs.
set -e
cd .
PY=${PY_GEMMA4:-python}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
SFT=./rl_sft_gemma4_e4b_cardiff_tierC_generator
DPO=./rl_dpo_gemma4_e4b_cardiff_reasoning_v2_generator
PREF=./rl_preference_data_gemma4_cardiff_judge/preference_pairs_lenmatched.json
$PY scripts/python_training/rl_train_dpo_gemma4.py \
  --model_name_or_path google/gemma-4-E4B-it \
  --sft_adapter_path $SFT \
  --preference_data_path $PREF \
  --output_dir $DPO \
  --num_train_epochs 3 --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 --learning_rate 3e-5 --beta 0.5 \
  --logging_steps 5 --save_strategy no --bf16 True --report_to none
echo "=== DONE reasoning-DPO v2 -> $DPO ==="
touch .reasoning_dpo_v2_DONE
