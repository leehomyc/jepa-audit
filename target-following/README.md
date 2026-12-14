# Did the controller reach the new goal?

> [Follow-up on reachable PushT goals](reachable/) · We constructed and replayed paths to 230 alternative destinations. Across three checkpoints, showing the new image increased hits on its target from 1/690 to 204/690. [Watch both runs](https://hyang.org/jepa-audit/target-following/#reachable).

[Watch the simulations](https://hyang.org/jepa-audit/target-following/) · [Video](follow.mp4) · [1,800 pairs](pairs.csv) · [Counts](summary.json) · [Trajectories](states.jsonl.gz)

The [first goal swap](../goal-swap/) measured whether the controller still reached its original target A. Missing A can be the right response to a different goal. We now score the same replacement target B twice. How often did the controller get there when it saw A, and how often when it saw B?

| Task | Reached B while shown A | Reached B while shown B | Gained a hit | Lost a hit |
|---|---:|---:|---:|---:|
| TwoRoom | 183/900 (20.3%) | **789/900 (87.7%)** | 609 | 3 |
| PushT | 7/900 (0.8%) | **41/900 (4.6%)** | 35 | 1 |

The navigation result was consistent across checkpoints. On 190 of 300 TwoRoom slots, all three reached B only when shown B. The reverse happened on one slot. For PushT, those counts were seven and zero. The 900 comparisons per task reuse 300 evaluation slots. These are descriptive results, with three trained models per task.

![Rates of reaching B when shown A or B in both simulations](scores.png)

## Score both destinations

| Task | Train seed | Shown A, hit A | Shown A, hit B | Shown B, hit A | Shown B, hit B |
|---|---:|---:|---:|---:|---:|
| TwoRoom | 3072 | 300 | 58 | 132 | 263 |
| TwoRoom | 3073 | 300 | 61 | 129 | 264 |
| TwoRoom | 3074 | 300 | 64 | 131 | 262 |
| PushT | 3072 | 256 | 2 | 40 | 13 |
| PushT | 3073 | 258 | 2 | 46 | 13 |
| PushT | 3074 | 259 | 3 | 38 | 15 |

Each cell covers 300 trials. On TwoRoom, the old target was reached in 900/900 correct-image runs and 392/900 swapped runs. A [random policy](https://github.com/leehomyc/jepa-audit/blob/9158daa88932532fd3fd79a3a0df76d23a142e01/results/sun/random_policy.csv) reached A in 63/300 (21%). On PushT the corresponding counts were 773/900, 124/900 and 10/300 (3.3%). The archived random trial is counted once per slot. It benchmarks A only. The same controller seeing A is the control for reaching B.

**Did they end at B or just pass through it?** As a secondary check, count only the last state. TwoRoom finishes within B's scoring region 73/900 times when shown A and 788/900 when shown B. PushT finishes at B on 3/900 versus 32/900. This check was added after reviewing the full-window results.

**Both targets can be reached in one run.** With B shown, 343 TwoRoom and 24 PushT trajectories reached both A and B. If we stop at the first A hit as the earlier evaluator did, the observed B hits fall to 501/900 and 20/900 respectively. Counting only the first 25 actions, seeing B changes B hits from 179 to 519 in TwoRoom and 5 to 15 in PushT. Excluding the 66 TwoRoom comparisons already within B's success region at step zero leaves 123/834 versus 723/834. No PushT comparison began in B's success region.

**Scope.** We used the [released multitask INTACT + SADL Direct controllers](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/RESULTS.md). A target from another demonstration may be infeasible from the current state, especially for a block that must be pushed into position and orientation. No expert feasibility test was run per swap. The navigation and manipulation criteria differ. The study measures target following for these particular substitutions, without evaluating language, sim-to-real transfer or the newly announced system.

## Protocol

- **Pairing.** For each task and training seed 3072, 3073 and 3074, evaluation seeds 0, 1 and 42 each select 100 slots. Each slot starts from a dataset state with up to five preceding expert actions. TwoRoom has 299 unique episode/step pairs across its 300 slots. PushT has 300. A is the frame 25 steps ahead. B is the analogous goal from slot (i + 50) modulo 100 in the same batch. We roll only the policy's goal pixels, without altering dynamics or the state target used by the original evaluator.
- **Equal exposure.** We ran 3,600 fresh CPU rollouts with the FP32 Direct planner. After each native step, the observer records the native hit and state before suppressing termination. Neither run freezes on an A hit. Both receive the full 50 actions. A plan spans 25 actions. Scoring is any hit at steps 1–50. TwoRoom uses Euclidean distance below 16. PushT requires joint pusher/block position error below 20 and wrapped angle error below 20 degrees.
- **Reset control.** In a preliminary unseeded repeat, input pixels and action histories matched. Physical block poses differed in 213/900 PushT pairs after setup, by up to 3.04 simulator position units or 0.040 rad in orientation. The installed PushT state setter advances physics. An additional unseeded H100 check of training seed 3072 found 74/300 differing poses. In the final PushT runs, we set each simulator reset seed to 1000 × evaluation seed + slot, then checked equality of the full initial observation, block velocity, angular velocities, target arrays, initial action history and image hashes across arms. TwoRoom required no reset change. See [reset measurements](reset_check.csv) and [batch hashes](batch_hashes.csv).
- **Original audit.** These controls retain the earlier dataset IDs but use a different execution protocol. The [archived GPU replay](../goal-swap/pairs.csv) reported 771/900 and 125/900 hits on A for original and swapped inputs. The new figures differ on two and one individual outcomes respectively. The preliminary unseeded CPU repeat reached B on 7 versus 40 trials. The fixed-reset comparison reached B on 7 versus 41. We keep the original dataset and the follow-up separate.
- **Video.** The example trajectories are illustrative, chosen after scoring. TwoRoom shows slot 19 (episode 2558, step 4) with a successful reroute through the door. The added ring marks B's 16-unit success region, invisible to the controller. PushT shows slot 0 (episode 60, step 79) with both runs missing B. Both use training seed 3072, evaluation seed 0. We show all 50 actions at 10 actions per second. Thumbnails show the goal images, with a fixed crop in PushT. The green T alone does not define success.

## Reproduce

With Python 3.10 or later, run from the repository root.

```bash
python3 target-following/check.py
```

The standard-library checker recalculates both goal scores from every stored path and checks the recorded native A hit, paired initial states, targets, reference IDs, per-seed counts and totals. In pairs.csv each two-letter column gives the first hit step, with zero for a miss. The first letter is the image shown and the second is the state scored. Raw simulator frames are excluded from the data bundle. Candidate replacement targets are reconstructed from the donor row in the same batch. The checker cannot prove what an unrecorded policy saw or regenerate the input pixels from a digest.

For new rollouts, follow the [Direct setup](../docs/REPRODUCE.md) through dataset and checkpoint preparation. Use the prepared Python environment on Linux and a fresh output path. The launcher copies the pinned evaluator to a temporary directory, uses CPU inference, and saves extra frames for the two filmed batches.

```bash
set -eu
P=target-following
python "$P/batches.py" --root "$SCRATCH/direct" --out "$SCRATCH/dual-raw" --workers 2
python "$P/pack.py" --raw "$SCRATCH/dual-raw" --out "$SCRATCH/dual-report"
python "$P/check.py" --dir "$SCRATCH/dual-report"
```

The archived references are kept fixed when rebuilding. Hardware, numeric kernels and package versions can affect exact paths. To repeat the initial-state diagnostic in a separate directory, run the following. Counts from unseeded resets will vary.

```bash
REPLAY_UNSEEDED=1 python "$P/batches.py" --root "$SCRATCH/direct" --out "$SCRATCH/unseeded" --workers 2
python "$P/reset_audit.py" "$SCRATCH/unseeded" "$SCRATCH/reset_check.csv"
```
