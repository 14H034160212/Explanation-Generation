#!/bin/bash
# Corrected (adapter-composed) re-evaluation of LLaMA-2 and Qwen3. GPU 3/4 only: waits until one
# of them has enough free memory, never touches other jobs; a failed step is retried, never skipped.
cd .
export HF_HUB_OFFLINE=1
L2=${PY_LLAMA2:-python}
Q3=${PY_GEMMA4:-python}
free_mb() { nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits; }
pick_gpu() { while true; do for g in 3 4; do [ "$(free_mb $g)" -ge "$1" ] && { echo $g; return; }; done; sleep 120; done; }
run() {  # need_mb cmd...
  local need=$1; shift
  for attempt in 1 2 3 4 5 6; do
    local g=$(pick_gpu $need)
    echo "[$(date)] GPU $g (attempt $attempt): $*"
    CUDA_VISIBLE_DEVICES=$g "$@" && return 0
    echo "[$(date)] failed; retry in 300s"; sleep 300
  done
  echo "[$(date)] GAVE UP: $*"; return 1
}
run 36000 $L2 scripts/rebuttal_iclr/llama2_eval_composed.py sft || exit 1
run 36000 $L2 scripts/rebuttal_iclr/llama2_eval_composed.py ha --dpo ./models/rl_dpo_hybrid_cross_domain_llama2_generator || exit 1
touch .l2fix_DONE
run 24000 $Q3 scripts/rebuttal_iclr/qwen3_eval_composed.py sft || exit 1
run 24000 $Q3 scripts/rebuttal_iclr/qwen3_eval_composed.py n5 --dpo ./rl_dpo_n5_qwen3_8b_generator --doms cardiff,sydney || exit 1
run 24000 $Q3 scripts/rebuttal_iclr/qwen3_eval_composed.py ha --dpo ./models/rl_dpo_hybrid_cross_domain_qwen3_generator --doms law,medy1,medy2 || exit 1
touch .q3fix_DONE
run 8000 $L2 scripts/rebuttal_iclr/fix_audit.py > logs/fix_audit.log 2>&1
touch .fix_ALL_DONE
