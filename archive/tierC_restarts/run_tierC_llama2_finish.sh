#!/bin/bash
cd .
PY=${PY_LLAMA2:-python}3
export CUDA_VISIBLE_DEVICES=3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE=meta-llama/Llama-2-13b-hf
VERIFIER=./models/qiming_alpaca_7B_Cardiff_Sydney_merged_verifier_way_2

# ---------- SYDNEY: resume from DPO (SFT + pref ready) ----------
echo "########## SYDNEY DPO ##########"
$PY scripts/python_training/rl_train_dpo.py \
  --model_name_or_path $BASE \
  --sft_adapter_path ./rl_sft_llama2_13b_sydney_tierC_generator \
  --preference_data_path ./rl_preference_data_llama2_sydney_tierC/preference_pairs.json \
  --output_dir ./rl_dpo_llama2_13b_sydney_tierC_generator \
  --num_train_epochs 5 --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 --learning_rate 5e-5 \
  --lora_r 16 --lora_alpha 32 --bf16 True && \
$PY scripts/python_training/rl_evaluation.py \
  --test_data_path ./preference_data/Paul_new_data/Sydney_tierC_generator_test.json \
  --sft_model_path $BASE --sft_lora_path ./rl_sft_llama2_13b_sydney_tierC_generator \
  --dpo_model_path $BASE --dpo_lora_path ./rl_dpo_llama2_13b_sydney_tierC_generator \
  --verifier_path $VERIFIER \
  --output_path ./rl_eval_results/llama2_sydney_tierC_eval.json \
  --device cuda:0 --verifier_device cuda:0 --nli_device cpu && \
touch .tierC_llama2_sydney_DONE && echo "SYDNEY DONE"

# ---------- CARDIFF: resume from build_pref (SFT ready, pref missing) ----------
echo "########## CARDIFF build_pref ##########"
$PY scripts/python_training/rl_build_preference_data_nli.py \
  --model_type llama2 --score_method hybrid \
  --generator_path $BASE --lora_adapter_path ./rl_sft_llama2_13b_cardiff_tierC_generator \
  --verifier_path $VERIFIER \
  --data_path ./preference_data/Paul_new_data/Cardiff_tierC_generator_train.json \
  --output_path ./rl_preference_data_llama2_cardiff_tierC/preference_pairs.json \
  --num_samples 3 --min_score_gap 0.03 --max_questions 500 \
  --generator_device cuda:0 --nli_device cpu --verifier_device cuda:0 --cache_dir ./cache && \
$PY scripts/python_training/rl_train_dpo.py \
  --model_name_or_path $BASE \
  --sft_adapter_path ./rl_sft_llama2_13b_cardiff_tierC_generator \
  --preference_data_path ./rl_preference_data_llama2_cardiff_tierC/preference_pairs.json \
  --output_dir ./rl_dpo_llama2_13b_cardiff_tierC_generator \
  --num_train_epochs 5 --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 --learning_rate 5e-5 \
  --lora_r 16 --lora_alpha 32 --bf16 True && \
$PY scripts/python_training/rl_evaluation.py \
  --test_data_path ./preference_data/Paul_new_data/Cardiff_tierC_generator_test.json \
  --sft_model_path $BASE --sft_lora_path ./rl_sft_llama2_13b_cardiff_tierC_generator \
  --dpo_model_path $BASE --dpo_lora_path ./rl_dpo_llama2_13b_cardiff_tierC_generator \
  --verifier_path $VERIFIER \
  --output_path ./rl_eval_results/llama2_cardiff_tierC_eval.json \
  --device cuda:0 --verifier_device cuda:0 --nli_device cpu && \
touch .tierC_llama2_cardiff_DONE && echo "CARDIFF DONE"

touch .tierC_llama2_ALL_DONE
echo "########## LLAMA2 FINISH DONE ##########"
