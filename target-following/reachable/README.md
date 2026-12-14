# Can the controller follow a different, reachable goal?

[Video and results](https://hyang.org/jepa-audit/target-following/#reachable) · [690 pairs](pairs.csv) · [Summary](summary.json) · [Action sequences and states](branches.jsonl.gz)

The original [cross-episode swap](../) measured how often a PushT controller reached a target from a different demonstration. Some such goals might be impossible. Here we construct a new destination B from each eligible start and show a path that reaches it in 25 actions. The controller receives only the goal image plus its usual starting observation and history. It gets 50 actions to succeed.

## Change only the picture

| Training seed | Pairs | Reached B seeing A | Reached B seeing B | Reached A seeing A |
|---|---:|---:|---:|---:|
| 3072 | 230 | 0 | 72 | 196 |
| 3073 | 230 | 0 | 62 | 199 |
| 3074 | 230 | 1 | 70 | 198 |
| Total | 690 | 1 (0.14%) | **204 (29.6%)** | 593 (85.9%) |

Changing the image turned 203 misses on B into hits. No B hit became a miss. The same 230 starts appear for all three checkpoints. At least one checkpoint reached B on 102 starts. All three reached it on 31. The filmed example, episode 60 step 79, is the first retained pair with training seed 3072. We hold the first successful frames at steps 25 and 33. Aggregate scoring always considers all 50 actions.

**Why the two percentages answer different questions.** Comparing 1 with 204 holds the scoring target B fixed. It tests the effect of the picture. Comparing 593 with 204 scores each policy run against the goal it saw. B required more displacement, with a median of 84.16 simulator units versus 22.93 for A. The new goals also come from a different distribution. The 85.9% versus 29.6% comparison does not isolate the difficulty of changing goals.

**Secondary checks.** At step 50 alone, B hits were 0 versus 165. Scoring just the T’s position and angle gives 60 versus 246. In the exploratory subset where both targets required over 40 units of block movement and the original expert replay reached A, there were 75 starts and 225 pairs. A was reached 194 times when shown A and B was reached 90 times when shown B. B hit counts in that subset went from 1 to 90. These filters do not equalize every aspect of task difficulty.

## How targets were constructed

1. Screen all 300 existing PushT start slots. Start from the same restored state and per-slot reset seed as the [previous paired evaluation](../README.md). A is the original demonstration frame 25 actions ahead.
2. Rotate each of the next 25 two-dimensional relative action vectors by the same angle. Try both signs for 15, 30, 45, 60 and 90 degrees in that order, alternating the first sign by slot parity. Clip each action component to the legal range. Simulate each candidate from a fresh reset.
3. Use the first endpoint whose block center is over 40 units from both its starting location and A’s block center. Require in-bounds positions and an in-bounds final block. The two 20-unit success regions cannot overlap. Replay its actions after resetting again, and require the simulator to accept the endpoint. Select by this rule before running the learned policy on B.
4. 230 starts qualified. The 70 without a qualifying candidate received A in the new batch and were excluded before scoring. All 210 unchanged runs reproduced their original paths. Failure to find a candidate does not establish infeasibility. Original recorded actions hit A on 228 of the 230 included starts.
5. Reuse the unmodified A trajectories from the [controlled CPU run](../states.jsonl.gz). Substitute the rendered B image at every policy call. Verify starting observations, velocities, action histories, image hashes, IDs and original targets. Score the first hit at steps 1–50. Native PushT success requires joint pusher and block position error below 20 and wrapped block angle error below 20 degrees. Two-letter columns in pairs.csv show the input and scored target, in that order. Zero means no hit.
6. As a further check we read the exported actions back into the simulator. All 230 reached B at step 25 and reproduced the recorded paths. This proves reachability in this simulator. It does not imply that an expert would choose these paths or that the new goals are typical of training.

This is a follow-up on the [released INTACT + SADL models](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/RESULTS.md). The 4.6% B hit rate from the other-episode swap used a different target construction and a different denominator. Do not attribute the difference in rates solely to feasibility. No language input, hardware or newly announced model was tested here.

## Verify and rerun

From the repository root, standard Python 3.10+ can independently rescore the paths.

```bash
python3 target-following/check.py
python3 target-following/reachable/check_reachable.py
```

The independent physical replay requires the prepared Direct environment, including the PushT data. Follow [the setup instructions](../../docs/REPRODUCE.md) through dataset preparation. The path to that workspace should be "$SCRATCH/direct".

```bash
P=target-following
R="$P/reachable"
python "$R/replay_witness.py" --root "$SCRATCH/direct"
```

To rerun, first follow the [parent experiment](../README.md#reproduce) to produce the original raw logs and state archive in the same environment. Use new output folders. The raw logs include both arms, and this follow-up uses the original-image arm.

```bash
set -eu
P=target-following
R="$P/reachable"
for e in 0 1 42; do
  python "$R/make_goals.py" --root "$SCRATCH/direct" --reference "$P/reference.csv" --ev "$e" --out "$SCRATCH/alternatives"
done
python "$R/branches.py" --root "$SCRATCH/direct" --goals "$SCRATCH/alternatives" --out "$SCRATCH/alt-raw"
python "$R/pack_reachable.py" --goals "$SCRATCH/alternatives" --original "$SCRATCH/dual-raw" --tests "$SCRATCH/alt-raw" --base "$SCRATCH/dual-report/states.jsonl.gz" --dst "$SCRATCH/alt-report"
python "$R/check_reachable.py" --dir "$SCRATCH/alt-report" --base "$SCRATCH/dual-report/states.jsonl.gz"
```

Software and numerical differences can affect exact paths. First-hit counts and the checksums in this directory describe the archived runs.
