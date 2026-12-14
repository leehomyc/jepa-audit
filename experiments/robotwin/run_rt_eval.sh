#!/bin/bash
# Closed-loop RoboTwin eval of one trained cell under several conditions, sharded over parallel sim clients.
# usage: run_rt_eval.sh <cell> <seed_list_file> <nshards> <condition>...   condition = goal:perturb  (e.g. final:none sub:move)
S=${JEPA_WORK:?set JEPA_WORK}/sun; RT=$JEPA_WORK/robotwin/RoboTwin
cell=$1; list=$2; k=$3; shift 3
EXP=$S/runs_rt/$cell/exports/handover; OUT=$S/rt_results/$cell; mkdir -p $OUT
gpus=(${EVAL_GPUS:-0})   # space-separated GPU ids for the sim clients
for cond in "$@"; do
  goal=${cond%%:*}; pert=${cond##*:}
  for i in $(seq 0 $((k-1))); do
    sock=/tmp/rtpol_${cell}_${goal}_${pert}_$i.sock; g=${gpus[$((i % ${#gpus[@]}))]}
    ( CUDA_VISIBLE_DEVICES=$g $S/venv_train/bin/python -u $S/rt_policy_server.py $EXP $sock > $OUT/server_${goal}_${pert}_$i.log 2>&1 & echo $! > $OUT/server_${goal}_${pert}_$i.pid
      for t in $(seq 1 120); do [ -S $sock ] && break; sleep 2; done
      cd $RT; CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $RT/venv/bin/python -u $S/rt_eval.py --sock $sock --n 1000 --seed-dir $S/rt_seeds/pool --seed-list $list \
        --shard $i --nshards $k --goal $goal --perturb $pert --videos 2 --out $OUT/${goal}_${pert}_shard$i.json \
        > $OUT/client_${goal}_${pert}_$i.log 2>&1
      kill $(cat $OUT/server_${goal}_${pert}_$i.pid) ) &
  done
done
wait
echo "RT_EVAL_DONE $cell $(date)"
