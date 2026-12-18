#!/bin/bash
# Round 4 (fixed 2026-11-10 before running). GPU 3/4 only.
#  A. Qwen3-8B replication of judge+NLI: same 500 prompts, scorers, reward judge (Qwen3-8B),
#     pair rules and SimPO hyper-parameters as Gemma 4 / LLaMA-2; one seed (42).
#  B. LLaMA-2 judge+NLI: SimPO training seeds 2 and 3.   C. LLaMA-2 NLI-only control: seeds 2 and 3.
#  Then three judges and the masked audit on everything new.
# A GPU is picked under a file lock and the lock is held while the model loads, so two chains
# never start on the same free memory. A failed step is retried, never skipped.
cd .
export HF_HUB_OFFLINE=1
L2=${PY_LLAMA2:-python}
G4=${PY_GEMMA4:-python}
Q3=$G4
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

chain_qwen3() {
  local P=rl_preference_data_qwen3_shared
  local N=$(python3 -c "import json,os;f='$P/candidates.json';print(len(json.load(open(f))) if os.path.exists(f) else 0)")
  [ "$N" -ge 490 ] || run_gpu 26000 "3 4" $Q3 scripts/rebuttal_iclr/qwen3_pool_candidates.py
  python3 -c "import json;C=json.load(open('$P/candidates.json'));import sys;sys.exit(0 if all('judge_wins' in c for q in C for c in q['cands']) else 1)" \
    || POOL=$P/candidates.json run_gpu 24000 "3 4" $G4 scripts/rebuttal_iclr/gemma4_pool_judge.py
  POOLDIR=$P python3 scripts/rebuttal_iclr/llama2_pool_pairs.py || { echo "FAILED: qwen3 pairs"; exit 1; }
  for V in judgenli_lm nli; do
    local OUT=./models/rl_simpo_qwen3_shared_$V
    [ -f $OUT/adapter_model.safetensors ] || [ -f $OUT/adapter_model.bin ] || \
      run_gpu 42000 "3 4" $Q3 scripts/python_training/rl_train_simpo_qwen3.py --base Qwen/Qwen3-8B \
        --sft_adapter ./models/rl_sft_qwen3_8b_generator --pref $P/$V/preference_pairs.json --out $OUT \
        --epochs 3 --lr 5e-5 --beta 2.0 --gamma 1.0 --seed 42 --device cuda:0 --done_flag logs/.q3simpo_${V}_done
    run_gpu 24000 "3 4" $Q3 scripts/rebuttal_iclr/qwen3_eval_composed.py q3pool_$V --dpo $OUT
  done
  touch .r4_qwen3_DONE; echo "[$(date)] QWEN3 CHAIN DONE"
}

chain_l2seeds() {  # chain_l2seeds VARIANT
  local V=$1 P=rl_preference_data_llama2_shared
  for S in 2 3; do
    local OUT=./models/rl_simpo_llama2_shared_${V}_s$S
    [ -f $OUT/adapter_model.bin ] || [ -f $OUT/adapter_model.safetensors ] || \
      run_gpu 48000 "4 3" $L2 scripts/python_training/rl_train_simpo_llama2.py --pref $P/$V/preference_pairs.json --out $OUT \
        --epochs 3 --lr 5e-5 --beta 2.0 --gamma 1.0 --seed $S --device cuda:0
    run_gpu 38000 "4 3" $L2 scripts/rebuttal_iclr/llama2_eval_composed.py l2pool_${V}_s$S --dpo $OUT
  done
  touch .r4_l2_${V}_DONE; echo "[$(date)] LLAMA2 $V SEEDS DONE"
}

chain_qwen3 > logs/r4_qwen3.log 2>&1 &
A=$!
sleep 30
chain_l2seeds judgenli_lm > logs/r4_l2jn.log 2>&1 &
B=$!
sleep 30
chain_l2seeds nli > logs/r4_l2nli.log 2>&1 &
C=$!
wait $A; wait $B; wait $C
for f in .r4_qwen3_DONE .r4_l2_judgenli_lm_DONE .r4_l2_nli_DONE; do [ -f $f ] || { echo "FAILED: missing $f"; exit 1; }; done

python3 scripts/rebuttal_iclr/fix_judge_input.py || exit 1
PAIRS="Q3JN:Q3SFT,Q3NLIS:Q3SFT,Q3JN:Q3NLIS,L2JN_s2:L2SFT,L2JN_s3:L2SFT,L2NLIS_s2:L2SFT,L2NLIS_s3:L2SFT,L2JN_s2:L2NLIS_s2,L2JN_s3:L2NLIS_s3"
for J in Qwen/Qwen2.5-7B-Instruct meta-llama/Llama-3.1-8B-Instruct; do
  run_gpu 22000 "3 4" $G4 scripts/rebuttal_iclr/judge_hf.py --judge $J --pairs $PAIRS --gens rl_eval_results/fix_judge_generations.json --out rl_eval_results/rebuttal_fix_judge.json
done
run_gpu 26000 "3 4" $G4 scripts/rebuttal_iclr/judge_hf.py --judge google/gemma-4-31B-it --load4 --pairs $PAIRS --gens rl_eval_results/fix_judge_generations.json --out rl_eval_results/rebuttal_fix_judge.json
run_gpu 6000 "3 4" $L2 scripts/rebuttal_iclr/fix_audit.py > logs/fix_audit4.log 2>&1
touch .r4_DONE
echo "[$(date)] ROUND 4 DONE"
