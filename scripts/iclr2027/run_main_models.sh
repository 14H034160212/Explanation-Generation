#!/bin/bash
# Trains the models behind Table 2 of the paper. Settings were read back from the saved adapters,
# trainer states and logs of the original runs. Needs the PeerWise data (DATA.md) and one A100-class GPU.
#   bash scripts/iclr2027/run_main_models.sh llama2|qwen3|gemma4
# The original Alpaca-7B verifier is lost. VERIFIER must point to the reproduction
# (train_verifier_repro.py), so retrained pools will not be identical to the published ones in
# preference_pools/, which have the text of the questions removed.
set -euo pipefail
PY_LLAMA2=${PY_LLAMA2:-python}; PY_GEMMA4=${PY_GEMMA4:-python}
VERIFIER=${VERIFIER:-models/verifier_way2_repro}
T=scripts/python_training
DATA=preference_data/Paul_new_data/Merged_Sydney_Cardiff_Law_Medical_Y1_Y2/generator_merged_avg_3_lenexp_10.json
SFT="--num_train_epochs 3 --learning_rate 2e-4 --lora_r 16 --lora_alpha 32 --bf16 True --report_to none"
DPO="--num_train_epochs 5 --learning_rate 5e-5 --beta 0.1 --lora_r 16 --lora_alpha 32 --bf16 True --report_to none"
HA="--score_method hybrid --num_samples 3 --min_score_gap 0.05"
HM="--score_method multiplicative_acr --min_score_gap 0.05 --max_questions 500"
mkdir -p models preference_data

case "${1:-}" in
llama2)   # SFT effective batch 32, DPO effective batch 8, 239 pairs
  B=meta-llama/Llama-2-13b-hf; S=models/rl_sft_llama2_13b_generator; P=preference_data/rl_preference_data_hybrid_cross_domain_llama2
  $PY_LLAMA2 $T/rl_train_sft.py --model_name_or_path $B --data_path $DATA --output_dir $S \
    --per_device_train_batch_size 2 --gradient_accumulation_steps 16 $SFT
  mkdir -p $P; $PY_LLAMA2 $T/rl_build_preference_data_nli.py --model_type llama2 --generator_path $B --lora_adapter_path $S \
    --data_path $DATA --output_path $P/preference_pairs.json --verifier_path $VERIFIER --verifier_device cuda:0 $HA --max_questions 500
  $PY_LLAMA2 $T/rl_train_dpo.py --model_name_or_path $B --sft_adapter_path $S --preference_data_path $P/preference_pairs.json \
    --output_dir models/rl_dpo_hybrid_cross_domain_llama2_generator --per_device_train_batch_size 1 --gradient_accumulation_steps 8 $DPO ;;
qwen3)    # H_A pool: 1,000 questions, 632 pairs, DPO effective batch 2. H_M pool: 5 samples, 143 pairs, effective batch 8
  B=Qwen/Qwen3-8B; S=models/rl_sft_qwen3_8b_generator; P=preference_data/rl_preference_data_hybrid_cross_domain_qwen3; N=rl_preference_data_n5_qwen3
  $PY_GEMMA4 $T/rl_train_sft_qwen3.py --model_name_or_path $B --data_path $DATA --output_dir $S \
    --per_device_train_batch_size 2 --gradient_accumulation_steps 8 $SFT
  mkdir -p $P $N
  $PY_GEMMA4 $T/rl_build_preference_data_nli.py --model_type qwen3 --generator_path $B --lora_adapter_path $S \
    --data_path $DATA --output_path $P/preference_pairs.json --verifier_path $VERIFIER --verifier_device cuda:0 $HA --max_questions 1000
  $PY_GEMMA4 $T/rl_build_preference_data_nli.py --model_type qwen3 --generator_path $B --lora_adapter_path $S \
    --data_path $DATA --output_path $N/preference_pairs.json --verifier_path $VERIFIER --verifier_device cuda:0 $HM --num_samples 5
  $PY_GEMMA4 $T/rl_train_dpo_qwen3.py --model_name_or_path $B --sft_adapter_path $S --preference_data_path $P/preference_pairs.json \
    --output_dir models/rl_dpo_hybrid_cross_domain_qwen3_generator --per_device_train_batch_size 2 --gradient_accumulation_steps 1 $DPO
  $PY_GEMMA4 $T/rl_train_dpo_qwen3.py --model_name_or_path $B --sft_adapter_path $S --preference_data_path $N/preference_pairs.json \
    --output_dir rl_dpo_n5_qwen3_8b_generator --per_device_train_batch_size 1 --gradient_accumulation_steps 8 $DPO ;;
gemma4)   # 164 pairs, DPO effective batch 8
  B=google/gemma-4-E4B-it; S=rl_sft_gemma4_e4b_merged_generator; P=rl_preference_data_gemma4_merged
  $PY_GEMMA4 $T/rl_train_sft_gemma4.py --model_name_or_path $B --data_path $DATA --output_dir $S \
    --per_device_train_batch_size 2 --gradient_accumulation_steps 8 $SFT
  mkdir -p $P; $PY_GEMMA4 $T/rl_build_preference_data_nli.py --model_type gemma4 --generator_path $B --lora_adapter_path $S \
    --data_path $DATA --output_path $P/preference_pairs.json --verifier_path $VERIFIER --verifier_device cuda:0 $HM --num_samples 3
  $PY_GEMMA4 $T/rl_train_dpo_gemma4.py --model_name_or_path $B --sft_adapter_path $S --preference_data_path $P/preference_pairs.json \
    --output_dir rl_dpo_gemma4_e4b_merged_generator --per_device_train_batch_size 1 --gradient_accumulation_steps 8 $DPO ;;
*) echo "usage: $0 llama2|qwen3|gemma4"; exit 1 ;;
esac
echo "Next: scripts/iclr2027/run_fix_evals.sh (LLaMA-2, Qwen3) or scripts/python_training/rl_evaluate_gemma4.py, then fix_build_evalfiles.py and main15_audit.py"
