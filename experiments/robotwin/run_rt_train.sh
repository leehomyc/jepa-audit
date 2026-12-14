#!/bin/bash
# Train INTACT+SADL (Sun's code, Sun's 4-GPU contract) on RoboTwin handover_block piper demos.
R=${JEPA_WORK:?set JEPA_WORK}/sun; cd $R; . venv_train/bin/activate
export CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 INTACT_HDF5_STRIDED_READ=1 \
  INTACT_SKIP_UNUSED_PATCH_MEAN=1 TORCHINDUCTOR_CACHE_DIR=$R/.cache/inductor TRITON_CACHE_DIR=$R/.cache/triton \
  MPLCONFIGDIR=$R/.cache/mpl
mkdir -p runs_rt
# args: cell h5 epochs   (epochs chosen so both cells get ~2000 optimizer steps at global batch 256)
while read cell h5 ep; do
  [ -f runs_rt/$cell/COMPLETE.json ] && continue
  python -m torch.distributed.run --standalone --nproc_per_node=4 train_rt.py $cell $R/data_rt/$h5 $R/runs_rt/$cell $ep \
    > runs_rt/$cell.log 2>&1 || { echo "FAILED $cell"; tail -30 runs_rt/$cell.log; exit 1; }
  test -s "runs_rt/$cell/COMPLETE.json" || exit 1
  echo "DONE $cell $(date)"
done <<LIST
INTACT_HO10_S3072 handover_piper_10.h5 320
INTACT_HO50_S3072 handover_piper_50.h5 64
LIST
echo RT_TRAIN_ALL_DONE
