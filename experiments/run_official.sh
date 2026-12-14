#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?Pass the prepared SADL workspace}"
gpu=${GPU:-0}
mkdir -p scores
for family in four_task single_task; do
  for task in pusht tworoom; do
    for seed in 3072 3073 3074; do
      out="scores/direct_${family}_${task}_s${seed}.json"
      if [[ ! -s "$out" ]]; then
        python SADL/evaluate.py --checkpoint "ckpt_json/$family/seed$seed/$task" --data-dir hf/datasets --task "$task" --planner direct --gpu "$gpu" --output "$out"
      fi
    done
  done
done
for task in pusht tworoom; do
  for intervention in history goal; do
    out="scores/${task}_${intervention}.json"
    if [[ ! -s "$out" ]]; then
      python "$here/sadl_control.py" --source SADL --data hf/datasets --checkpoint "ckpt_json/four_task/seed3072/$task" --gpu "$gpu" --task "$task" --condition "$intervention" --output "$out"
    fi
  done
done
python "$here/pack_sadl.py" scores --out scores/trials.csv
