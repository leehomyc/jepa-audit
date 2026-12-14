#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?Pass the prepared LIBERO workspace}"
root=$PWD
cd open_solved_jepa
export HF_HOME="$root/hf" HF_HUB_OFFLINE=1 LIBERO_CONFIG_PATH="$PWD/.libero_cfg"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES="${GPU:-0}" MUJOCO_EGL_DEVICE_ID="${GPU:-0}"
export PYTHONPATH="$PWD/src:$root/LIBERO" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export SWAP_INSTRUCTION=0
export AUDIT_OUT="$root/checks"
mkdir -p "$AUDIT_OUT"
if [[ -e runs || -e no_forward || -e no_cka ]]; then
  echo 'Use a fresh working copy to avoid overwriting an earlier run.' >&2
  exit 2
fi
python src/train.py --modes visual_intact,frame_align,platonic_intact --steps 2200 --batch-size 128 --seed 3072 --out-dir runs
for dir in runs no_cka no_forward; do
  if [[ "$dir" != runs ]]; then
    export TANGENT_ONLY=1
    python "$here/ablate.py" "$dir" --out "$dir"
  else
    export TANGENT_ONLY=0
    python src/eval_mujoco.py --runs-dir runs --demos-only
    python "$here/plate_test.py" --runs runs --out "$root/pairs"
  fi
  python src/eval_offline.py --runs-dir "$dir" --out-json "$dir/offline_eval.json"
  python "$here/controls.py" "$dir"
  for suite in libero_spatial libero_object libero_goal libero_10; do
    python "$here/rollout.py" --runs-dir "$dir" --suites "$suite" --episodes-per-task 3 --skip-demos --out-file "$dir/closedloop_exact_$suite.json"
  done
done
mkdir swapped
ln -s "$PWD/runs/platonic_intact.pt" swapped/platonic_intact.pt
export SWAP_INSTRUCTION=1 TANGENT_ONLY=1
for suite in libero_spatial libero_object libero_goal libero_10; do
  python "$here/rollout.py" --runs-dir swapped --suites "$suite" --episodes-per-task 3 --skip-demos --out-file "swapped/closedloop_exact_$suite.json"
done
python "$here/drawer.py" --runs runs --out "$root/drawer"
