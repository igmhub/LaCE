#!/bin/bash
# The 31 leave-one-out models, 6 processes of 8 threads (login node, 6-8 minutes; LACE_LABEL=lace_mpg_kF for the emulator without u0)
cd "$(dirname "$0")"; export OMP_NUM_THREADS=8
label="${LACE_LABEL:-lace_mpg_u0}"; mkdir -p "$SCRATCH/$label/logs"
boxes=($(seq -f "mpg_%g" 0 29) mpg_central)
for lane in 0 1 2 3 4 5; do
  list=(); for i in "${!boxes[@]}"; do ((i % 6 == lane)) && list+=("${boxes[i]}"); done
  ~/miniconda3/envs/lace/bin/python -u train.py l1o "${list[@]}" > "$SCRATCH/$label/logs/l1o_$lane.log" 2>&1 &
done
wait
