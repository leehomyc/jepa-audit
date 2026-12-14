# What if we swap the goal?

> **Follow-up** · These records match starts by dataset ID, step and model inputs. A later replay found small differences in the physical pose after simulator reset. We now [control reset seeds and score both goals](../target-following/). The original GPU results below are preserved.

[Watch the paired replay](https://hyang.org/jepa-audit/goal-swap/) · [Video](goal-swap.mp4) · [All 900 pairs](pairs.csv) · [Counts](summary.json)

We ran 3,600 Direct trials across PushT and TwoRoom using the [INTACT + SADL release](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/RESULTS.md). All four means we checked matched to the precision reported. Individual seed scores can differ. This follow-up asks how much the released PushT controller relies on the goal image.

| Multitask training seed | Original image | Swapped image | Wins lost | Wins gained |
|---|---:|---:|---:|---:|
| 3072 | 255/300 | 41/300 | 215 | 1 |
| 3073 | 257/300 | 46/300 | 214 | 3 |
| 3074 | 259/300 | 38/300 | 222 | 1 |
| Total | 771/900 | 125/900 | 651 | 5 |

Each row uses the same 300 starts (evaluation seeds 0, 1 and 42, 100 each). The 900 comparisons span three checkpoints. On **155 of 300 starts** all three policies succeeded originally and missed after the swap. The base 3,600 already include the 900 original trials. Of the 900 swaps, 300 are in the initial audit and 600 are new. Filmed repeats add no observations to the totals.

## What changed

The [released evaluator](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/eval/protocol.py) restores a demonstration state and supplies up to five preceding expert actions. The target is 25 steps ahead. We shift the batch of goal images by 50 slots before every policy call, with the original simulator targets and 50-action budget unchanged. Each slot therefore has the same donor throughout. The Direct planner performs no candidate search. At each replan it generates five blocks of five primitive actions.

The evaluator checks both pusher and block position and the angle of the T against the original target state. The green graphic alone does not define success. Some replacement goals may be difficult or infeasible from a given start. Lower original-target success shows that the visual input affects behavior. We did not measure success on the replacement goal. This continuation test cannot establish unseen-task performance or validate a different multimodal system.

The [video](goal-swap.mp4) shows training seed 3072, evaluation seed 0, slot 0. It is the first pair. The pusher is blue. We show a fixed crop at ten simulator actions per second and hold the first successful frame at step 25. The right run lasts all 50 steps. We verified equal starting pixels and action histories for all 100 slots in the filmed batch, the exact goal permutation, and all 200 outcomes against the original records. The recording code only reads model inputs and simulator frames.

## Verify or rerun

From the repository root with Python 3.10 or newer, run `python3 goal-swap/check.py`. The verifier cross-checks the original outcomes and the first seed's swapped results against [trials.csv](../results/official/trials.csv), checks all 900 donor and start IDs, and recalculates every count. Checksums guard against file drift. These checks cannot reconstruct simulator behavior from CSV data alone.

For a fresh intervention, first follow the [Direct environment setup](../docs/REPRODUCE.md) through dataset preparation. Run these commands from the repository root in that environment. Use a new output directory. The script [sadl_control.py](../experiments/sadl_control.py) patches only a temporary evaluator copy.

```bash
set -eu
data="$SCRATCH/direct"
runs="$SCRATCH/goal-swap"
mkdir -p "$runs"
for seed in 3072 3073 3074; do
  python experiments/sadl_control.py --source "$data/SADL" \
    --checkpoint "$data/ckpt_json/four_task/seed$seed/pusht" \
    --data "$data/hf/datasets" --task pusht --condition goal \
    --gpu "${GPU:-0}" --output "$runs/${seed}_goal.json"
done
python goal-swap/check.py --runs "$runs" --out "$runs/pairs.csv"
diff -u goal-swap/pairs.csv "$runs/pairs.csv"
```

The rebuild compares fresh swaps with the archived correct-goal outcomes. Independent hardware and numerical settings may change outcomes. A mismatch for the original 3072 control stops the verifier. The full original audit includes instructions for re-evaluating the unmodified policies.
