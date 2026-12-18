#!/bin/bash
# Pre-specified LLaMA-2 replication of the Gemma 4 round-3 result (2026-11-09), then extra
# LLaMA-2 sampling seeds for the corrected SFT / H_A DPO evals. GPU 3/4 only; waits for memory;
# a failed step is retried, never skipped.
#  1 candidates (500 prompts x 3, LLaMA-2 SFT)   2 reasoning-judge wins (Qwen3-8B)
#  3 pairs: judgenli_lm (primary), nli (control)  4 SimPO on each (same objective/hparams as Gemma 4)
#  5 corrected evals (SFT-composed)               6 three judges   7 masked audit
#  8 sampling seeds 2,3 for SFT and H_A DPO
cd .
export HF_HUB_OFFLINE=1
L2=${PY_LLAMA2:-python}
G4=${PY_GEMMA4:-python}
P=rl_preference_data_llama2_shared
free_mb() { nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits; }
run_gpu() {
  local need=$1; shift
  for t in 1 2 3 4 5 6; do
    local g=""
    while [ -z "$g" ]; do
      [ "$(free_mb 4)" -ge "$need" ] && g=4 || { [ "$(free_mb 3)" -ge "$need" ] && g=3 || sleep 120; }
    done
    echo "[$(date)] GPU $g (attempt $t): $*"
    CUDA_VISIBLE_DEVICES=$g "$@" && return 0
    sleep 90
  done
  echo "FAILED: $*"; exit 1
}
DONE_N=$(python3 -c "import json,os;f='$P/candidates.json';print(len(json.load(open(f))) if os.path.exists(f) else 0)")
[ "$DONE_N" -ge 490 ] || run_gpu 38000 $L2 scripts/rebuttal_iclr/llama2_pool_candidates.py
python3 -c "import json;C=json.load(open('$P/candidates.json'));import sys;sys.exit(0 if all('judge_wins' in c for q in C for c in q['cands']) else 1)" \
  || POOL=$P/candidates.json run_gpu 24000 $G4 scripts/rebuttal_iclr/gemma4_pool_judge.py
python3 scripts/rebuttal_iclr/llama2_pool_pairs.py || exit 1
touch .l2rep_POOL_DONE
for V in judgenli_lm nli; do
  OUT=./models/rl_simpo_llama2_shared_$V
  [ -f $OUT/adapter_model.bin ] || [ -f $OUT/adapter_model.safetensors ] || \
    run_gpu 48000 $L2 scripts/python_training/rl_train_simpo_llama2.py --pref $P/$V/preference_pairs.json --out $OUT \
      --epochs 3 --lr 5e-5 --beta 2.0 --gamma 1.0 --seed 42 --device cuda:0
  run_gpu 38000 $L2 scripts/rebuttal_iclr/llama2_eval_composed.py l2pool_$V --dpo $OUT
done
touch .l2rep_TRAIN_DONE
python3 scripts/rebuttal_iclr/fix_judge_input.py || exit 1
PAIRS="L2JN:L2SFT,L2NLIS:L2SFT,L2JN:L2NLIS,L2JN:L2DPO"
for J in Qwen/Qwen2.5-7B-Instruct meta-llama/Llama-3.1-8B-Instruct; do
  run_gpu 22000 $G4 scripts/rebuttal_iclr/judge_hf.py --judge $J --pairs $PAIRS --gens rl_eval_results/fix_judge_generations.json --out rl_eval_results/rebuttal_fix_judge.json
done
run_gpu 26000 $G4 scripts/rebuttal_iclr/judge_hf.py --judge google/gemma-4-31B-it --load4 --pairs $PAIRS --gens rl_eval_results/fix_judge_generations.json --out rl_eval_results/rebuttal_fix_judge.json
run_gpu 6000 $L2 scripts/rebuttal_iclr/fix_audit.py > logs/fix_audit2.log 2>&1
touch .l2rep_DONE
echo "[$(date)] REPLICATION DONE"
for S in 2 3; do
  run_gpu 38000 $L2 scripts/rebuttal_iclr/llama2_eval_composed.py sft_s$S --seed0 $((1000*S))
  run_gpu 38000 $L2 scripts/rebuttal_iclr/llama2_eval_composed.py ha_s$S --seed0 $((1000*S)) --dpo ./models/rl_dpo_hybrid_cross_domain_llama2_generator
done
run_gpu 6000 $L2 scripts/rebuttal_iclr/fix_audit.py > logs/fix_audit3.log 2>&1
touch .l2seeds_DONE
echo "[$(date)] SEEDS DONE"
