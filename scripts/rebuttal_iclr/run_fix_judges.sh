#!/bin/bash
# Reasoning judges (Qwen2.5-7B, Llama-3.1-8B, Gemma-4-31B 4-bit) on the corrected LLaMA-2/Qwen3 evals.
# GPU 3/4 only; waits for memory, never skips a failed judge.
cd .
export HF_HUB_OFFLINE=1
PY=${PY_GEMMA4:-python}
P="L2DPO:L2SFT,Q3DPO:Q3SFT"
G=rl_eval_results/fix_judge_generations.json; O=rl_eval_results/rebuttal_fix_judge.json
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
    sleep 60
  done
  echo "FAILED: $*"; exit 1
}
for J in Qwen/Qwen2.5-7B-Instruct meta-llama/Llama-3.1-8B-Instruct; do
  run_gpu 22000 $PY scripts/rebuttal_iclr/judge_hf.py --judge $J --pairs $P --gens $G --out $O
done
run_gpu 26000 $PY scripts/rebuttal_iclr/judge_hf.py --judge google/gemma-4-31B-it --load4 --pairs $P --gens $G --out $O
touch .fix_judge_DONE
echo "[$(date)] FIX JUDGES DONE"
