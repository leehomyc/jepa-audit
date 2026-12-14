# RoboTwin handover_block with the SADL release

Retrains the unmodified SADL release (INTACT + SADL, `zju3dv/SADL@45dc31a`) on RoboTwin 2.0 `handover_block` PiPER demonstrations and evaluates it closed-loop in the simulator. Protocol and caveats: [docs/ANNOUNCEMENT.md](../../docs/ANNOUNCEMENT.md).

Linux with NVIDIA GPUs. Training uses Sun's 4-GPU contract. Every script reads `JEPA_WORK`, an empty scratch directory.

```bash
export JEPA_WORK=/path/to/scratch
mkdir -p $JEPA_WORK/sun && cd $JEPA_WORK/sun
git clone https://github.com/zju3dv/SADL.git && git -C SADL checkout 45dc31a0c7019231932fe28dce28d49037a8cdda
python3.10 -m venv venv_train && . venv_train/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r SADL/requirements.txt && deactivate
cp -r SADL SADL_rt
cp SADL_rt/src/model/config/train/data/cotrain_tworoom.yaml SADL_rt/src/model/config/train/data/cotrain_handover.yaml
cp /path/to/jepa-audit/experiments/robotwin/* .
mkdir -p data_rt rt_seeds/pool
```

The simulator setup applies RoboTwin's own two install-time edits from `scripts/_install.sh` at `1170211`: a UTF-8 fix to the SAPIEN URDF loader, and removal of the `collide` condition from an MPLib planner check. Both change the isolated simulator environment only. Note them when comparing against other RoboTwin numbers.

The pinned torch 2.6 fails to compile the encoder with the pinned transformers, which is why training uses torch 2.8.

1. **Simulator.** Download `embodiments.zip`, `objects.zip` and `dataset/handover_block/piper_clean_50.zip` from the Hugging Face dataset `TianxingChen/RoboTwin2.0` into `$JEPA_WORK/robotwin_dl`, then run `bash setup_robotwin.sh`. It pins RoboTwin to `1170211` and writes `piper_clean.yml`, two PiPER arms 0.6 m apart.
2. **Data.** Activate the simulator environment with `source "$JEPA_WORK/robotwin/RoboTwin/venv/bin/activate"` from `$JEPA_WORK/sun`. Convert the first 10 and all 50 demonstrations to the release's HDF5 layout:
   `python -I robotwin_to_lewm.py --src $JEPA_WORK/robotwin/RoboTwin/data_src/piper_clean_50/data --out data_rt/handover_piper_10.h5 --episodes 10`, then the same with 50. Frames are decoded with OpenCV: the legacy JPEGs come out with red and blue swapped under PIL.
3. **Training.** `bash run_rt_train.sh` trains both cells with `torchrun` on 4 GPUs and exports `runs_rt/<cell>/exports/handover`.
4. **Test seeds.** `python -u rt_seeds.py <worker> <n_workers> <attempts> rt_seeds/pool`, in parallel with the RoboTwin environment. Seeds start at 100001. Only seeds the scripted expert solves are kept, with its head-camera frames as goal images.
5. **Evaluation.** Write the chosen seeds to a file, then
   `EVAL_GPUS="1 2 3" bash run_rt_eval.sh INTACT_HO10_S3072 seeds.txt 3 final:none sub:none final:move`.
   Each shard starts `rt_policy_server.py` in the training environment and `rt_eval.py` in the RoboTwin environment, connected by a Unix socket.

6. **Controls.** In the RoboTwin environment: `python -u rt_replay.py <piper_clean_50 data dir> 0 10 replay.json` replays recorded joint targets. `python -u rt_dataset_pool.py <piper_clean_50 data dir> 0 20 rt_seeds/dataset_pool` builds a seed pool from the recording itself; evaluate it with `SEED_DIR=rt_seeds/dataset_pool TAG=dstrain bash run_rt_eval.sh ...` on a list of its seeds. `EXEC_ACTIONS=5` replans after every 5 joint targets. `python -u rt_framecount.py 5,8,12` counts the current expert's frames on dataset seeds. In the training environment: `python rt_offline_error.py runs_rt/<cell>/exports/handover data_rt/handover_piper_50.h5 <n_train> offline.json`.
7. **Export.** `python3 rt_export.py rt_results <out_dir>` writes the CSV and JSON files in `results/robotwin`, which `verify.py` checks. `rt_rerender_sub.py` redraws subgoal clips recorded before the renderer fix.

`param_count.py` in `experiments/sun` gives the size of the paper configuration on this task.
