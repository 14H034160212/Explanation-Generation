#!/bin/bash
# Round 5 (fixed 2026-11-10 before running). GPU 3/4 only.
# Qwen3-8B shared-pool SimPO, training seeds 2 and 3, for judge+NLI and the NLI-only control
# (same pairs and hyper-parameters as the seed-42 runs of round 4). Qwen3 decodes greedily, so the
# only difference between seeds is training. Then three judges and the masked audit.
cd .
export HF_HUB_OFFLINE=1
L2=${PY_LLAMA2:-python}
Q3=${PY_GEMMA4:-python}
LOCK=logs/.round4_gpu.lock
free_mb() { nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits; }
run_gpu() {  # run_gpu NEED_MB "GPUS" cmd...
  local need=$1 gpus=$2; shift 2
  for t in 1 2 3 4 5 6; do
    exec 9>$LOCK
    local g=""
    while true; do
      flock 9
      for x in $gpus; do [ "$(free_mb $x)" -ge "$need" ] && { g=$x; break; }; done
      [ -n "$g" ] && break
      flock -u 9; sleep 120
    done
    echo "[$(date)] GPU $g (attempt $t): $*"
    CUDA_VISIBLE_DEVICES=$g "$@" &
    local pid=$!
    sleep 300; flock -u 9
    wait $pid && return 0
    sleep 90
  done
  echo "FAILED: $*"; exit 1
}
chain() {  # chain VARIANT
  local V=$1 P=rl_preference_data_qwen3_shared
  for S in 2 3; do
    local OUT=./models/rl_simpo_qwen3_shared_${V}_s$S
    [ -f $OUT/adapter_model.safetensors ] || [ -f $OUT/adapter_model.bin ] || \
      run_gpu 42000 "3 4" $Q3 scripts/python_training/rl_train_simpo_qwen3.py --base Qwen/Qwen3-8B \
        --sft_adapter ./models/rl_sft_qwen3_8b_generator --pref $P/$V/preference_pairs.json --out $OUT \
        --epochs 3 --lr 5e-5 --beta 2.0 --gamma 1.0 --seed $S --device cuda:0 --done_flag logs/.q3simpo_${V}_s${S}_done
    run_gpu 24000 "3 4" $Q3 scripts/rebuttal_iclr/qwen3_eval_composed.py q3pool_${V}_s$S --dpo $OUT
  done
  touch .r5_q3_${V}_DONE; echo "[$(date)] QWEN3 $V SEEDS DONE"
}
chain judgenli_lm > logs/r5_q3jn.log 2>&1 &
A=$!
sleep 60
chain nli > logs/r5_q3nli.log 2>&1 &
B=$!
wait $A; wait $B
for f in .r5_q3_judgenli_lm_DONE .r5_q3_nli_DONE; do [ -f $f ] || { echo "FAILED: missing $f"; exit 1; }; done
python3 scripts/rebuttal_iclr/fix_judge_input.py || exit 1
PAIRS="Q3JN_s2:Q3SFT,Q3JN_s3:Q3SFT,Q3NLIS_s2:Q3SFT,Q3NLIS_s3:Q3SFT,Q3JN_s2:Q3NLIS_s2,Q3JN_s3:Q3NLIS_s3"
for J in Qwen/Qwen2.5-7B-Instruct meta-llama/Llama-3.1-8B-Instruct; do
  run_gpu 22000 "3 4" $Q3 scripts/rebuttal_iclr/judge_hf.py --judge $J --pairs $PAIRS --gens rl_eval_results/fix_judge_generations.json --out rl_eval_results/rebuttal_fix_judge.json
done
run_gpu 26000 "3 4" $Q3 scripts/rebuttal_iclr/judge_hf.py --judge google/gemma-4-31B-it --load4 --pairs $PAIRS --gens rl_eval_results/fix_judge_generations.json --out rl_eval_results/rebuttal_fix_judge.json
run_gpu 6000 "3 4" $L2 scripts/rebuttal_iclr/fix_audit.py > logs/fix_audit5.log 2>&1
touch .r5_DONE
echo "[$(date)] ROUND 5 DONE"
