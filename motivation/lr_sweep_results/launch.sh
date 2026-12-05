#!/bin/bash
# L=32 LR sweep on local GPUs 1-7. Logs in lr_sweep_results/logs/, metrics in lr_sweep_results/*.json.
cd "$(dirname "$0")/.."
LRS=(1e-4 3e-4 1e-3 3e-3 1e-2 3e-2)
run() { uv run python lr_sweep.py --mode $1 --lr $2 --device cuda:$3 > lr_sweep_results/logs/$1_lr$2.log 2>&1; }
# GPUs 1-3: backward at the 3 lowest LRs, then forward at the 3 highest.
for i in 0 1 2; do (run backward ${LRS[$i]} $((i+1)); run forward ${LRS[$((i+3))]} $((i+1))) & done
# GPUs 4-6: backward at the 3 highest LRs.
for i in 3 4 5; do (run backward ${LRS[$i]} $((i+1))) & done
# GPU 7: plain at all LRs (minutes each), then forward at the 3 lowest.
(for lr in "${LRS[@]}"; do run none $lr 7; done; for i in 0 1 2; do run forward ${LRS[$i]} 7; done) &
wait
echo SWEEP DONE
