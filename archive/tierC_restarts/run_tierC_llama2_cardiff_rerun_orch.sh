#!/bin/bash
cd .
log(){ echo "[l2-rerun $(date '+%m-%d %H:%M')] $*"; }
log "waiting for LLaMA-2 Sydney to finish (frees clean GPU 0)..."
while [ ! -f .tierC_llama2_sydney_DONE ]; do sleep 180; done
log "GPU 0 free. Re-running LLaMA-2 Cardiff on GPU 0 with expandable_segments."
sed -e 's/__GPU__/0/' \
    -e 's#export CUDA_VISIBLE_DEVICES=3#export CUDA_VISIBLE_DEVICES=3\nexport PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True#' \
    run_tierC_llama2_cardiff.sh > run_tierC_llama2_cardiff_gpu0.sh
rm -f .tierC_llama2_cardiff_DONE
setsid bash run_tierC_llama2_cardiff_gpu0.sh > rl_tierC_llama2_cardiff.log 2>&1 < /dev/null &
log "launched. (old orchestrator will touch .tierC_ALL_DONE once both llama2 markers exist)"
