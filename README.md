# Did the robot pull the plate back?

> **New experiment with Sun et al.’s released checkpoints** · [Did the controller reach the new goal?](https://hyang.org/jepa-audit/target-following/) On 1,800 pairs, showing the new target raised success from 20.3% to 87.7% on TwoRoom and from 0.8% to 4.6% on PushT. [Code and trajectories](target-following/) · [Follow-up with verified reachable targets](target-following/reachable/)

**A JEPA replication with a simple object-level test.** [Interactive results](https://hyang.org/jepa-audit/) · [Five-page research note](docs/report.pdf) · [Methods](docs/METHOD.md) · [Run it](docs/REPRODUCE.md) · [All scores](results/summary.json)

We trained a language-conditioned robot policy in simulation. On 30 fresh offline push/pull windows, the predicted action reversed direction **30 times**. Then we tracked the object in ten new pairs of rollouts.

| What moved back at least 2 cm? | Keep pushing | Switch to pull |
|---|---:|---:|
| Gripper | 0/10 | **10/10** |
| Plate | 0/10 | **0/10** |

![Matched rollouts from start 34. In the right panel the gripper moves back when asked to pull. The plate stays close to its position at the switch.](assets/plate-test.gif)

[Watch the MP4](assets/plate-test.mp4) · [Inspect this pair’s hand and plate coordinates](results/plate/pair_34.json) · [All paired trajectories](results/plate)

Continuing to push moved the plate **11.39 cm farther forward** on average. Switching to pull reduced that to **0.11 cm forward**. The hand moved back 6.31 cm on average. The command changed the behavior, but the plate stayed close to its position at the switch.

We count a return after at least 2 cm forward and 2 cm back along the table’s y-axis. The biggest plate return was 1.31 cm. With a 1 cm threshold, 3/10 plates qualify. Each pair shares its starting state and action history through the first new plan. We show the first fresh start, 34. The example used in the upstream demo, start 20, is archived separately.

> **Who trained what?** We replayed the [released INTACT + SADL weights](https://huggingface.co/DavidSunok/SADL) for image-goal experiments. For language tests, including the plate, we trained the independent [open_solved_jepa reconstruction](https://github.com/vanwayplus/open_solved_jepa/tree/06d9d051a2b2f953822b526c07afe4f863726a92) and two loss ablations. As of December 14, 2026, we could not verify an official paper or checkpoint for the December multimodal announcement. These experiments make no claim about that specific system.

## What did the announcement itself show?

As of December 14, we could not verify a public release of the newly announced model. Screenshots relayed with two handover clips describe an **18M-parameter model with no language** (没有语言). The clips and screenshots are secondhand. The task resembles RoboTwin `handover_block`. Neither the model architecture nor a language effect can be identified from these clips. Taken at face value, the author's own description rules language out of this demo, so it cannot support the multimodal claim.

Our separate simulation experiment trained the release's 9.1M shared-core configuration on 10 and 50 RoboTwin demonstrations. The paper configuration would have 21.1M parameters for this action space. Neither number establishes which system produced the clips.

| Demonstrations | Final goal | Subgoal | Moved block |
|---|---:|---:|---:|
| 10 | 0/14 | 0/14 | 0/14 |
| 50 | 0/14 | 0/14 | 0/14 |

All six cells use the same 14 expert-solvable test seeds and finished without runtime errors. Replaying the recorded expert targets through the same control path succeeds 10/10. The 10-demonstration model also fails all 20 recorded scenes when given the recording's own goal images, including the 10 it was trained on. Offline, both models predict arm motion well, but their gripper predictions are barely better than holding the gripper still. In the rollouts the arms move toward the block and no episode ends with it delivered. This is one training seed of the smaller configuration, in a simulator whose scripted expert has changed since the dataset was recorded. We could not reproduce the demo with the released code. That does not show the clips are false.

[Evidence ledger, protocol and parameter count](docs/ANNOUNCEMENT.md) · [RoboTwin scripts](experiments/robotwin)

## How much does language matter?

Five policies, one training seed, 2,200 updates per policy. The sixth row reuses the full policy with a different instruction. We ran all six on the same 120 LIBERO starts. Each suite has ten seen tasks and three held-out starts per task.

| Condition | Spatial | Object | Goal | LIBERO-10 | Total | Success |
|---|---:|---:|---:|---:|---:|---:|
| Visual oracle | 24 | 16 | 18 | 10 | 68/120 | 56.7% |
| Static frame alignment | 12 | 2 | 5 | 2 | 21/120 | 17.5% |
| **Full tangent policy** | 19 | 19 | 24 | 4 | 66/120 | 55.0% |
| Without CKA loss | 19 | 18 | 26 | 7 | 70/120 | 58.3% |
| Without forward MSE | 23 | 17 | 20 | 6 | 66/120 | 55.0% |
| Wrong instruction | 8 | 0 | 0 | 0 | 8/120 | 6.7% |

The community report gives 62/120 for the full policy and 21/120 for static alignment. Our paired full-minus-static gap was +37.5 points (95% task bootstrap interval +27.5 to +47.5). The two training recipes differ in regularization and supervision as well as language alignment. The visual oracle, which receives future demonstration frames, was the largest mismatch. It scored 68/120 here versus 46/120 in the reference, reversing its aggregate ranking with the language model. The cause is unresolved.

- **Change the instruction.** We rotated the ten commands in each suite by five positions. The simulator kept scoring the original task. All eight successes under wrong text occurred in Spatial.
- **Remove a loss.** The no-CKA run turns off the centered kernel alignment term. The no-forward run zeroes only the explicit forward latent MSE. Other training objectives still supervise changes in state. The full model’s gaps were -3.3 points (95% task bootstrap interval -14.2 to +7.5) and +0.0 points (95% task bootstrap interval -11.7 to +11.7), respectively. The full and no-forward policies tied on total successes yet disagreed on 32 of 120 starts, 16 in each direction. One seed leaves substantial uncertainty.
- **Hold the scene fixed.** In a separate demo, the trained model completed all three commands from [the same initial scene](assets/demo1_identical_room_3branch.mp4).

[720 rollout records](results/libero/rollouts.jsonl) · [Training curves and validation](results/libero/training.json) · [Paired intervals](results/summary.json) · [Exact changes](experiments/ablate.py)

## Which scores replicate?

| Full policy | Community report | Our rerun | Fresh demos 30–33 |
|---|---:|---:|---:|
| Transition cosine | 0.738 | 0.731 | 0.726 |
| Linear CKA | 0.723 | 0.725 | 0.719 |
| LIBERO-Goal retrieval, top 1 | 40/40 | 40/40 | 40/40 |
| Action reversal, six command pairs | 120/180 | 118/180 | 122/180 |
| Adverb scaling | 26/160 | 33/160 | 35/160 |

**Is 0.73 high?** No baseline accompanies it upstream. On the same 960 transitions and latent space, repeating the previous displacement scores **0.61** without language, and the mean displacement for the instruction scores 0.18. The language model clears the momentum predictor by 0.12. The visual oracle and static-alignment models fall below theirs. [Trivial predictors](results/libero/trivial_baselines.json)

The source sampler draws **22 of 180** reversal windows from training demonstrations, all in pick-up/put-down. We kept the original evaluator for comparison and repeated it with a disjoint episode pool. The fresh full model passed 30/30 push/pull checks but only 1/30 open/close checks. These are correlated windows with a directional criterion.

**Retrieval and action prediction ask different questions.** Retrieval uses later observations. On 160 fresh episodes, the correct command yielded the lowest motion error among ten candidates only 88 times. Across all 8,640 wrong-command predictions, average motion error rose from 0.0367 to 0.0497. Zeroing previous actions increased it to 0.1347.

**“Hurry” depended on the measurement window.** In [the source-style replay](assets/demo2_unseen_adverb_speed.mp4), the gentle prompt opened the drawer, and the urgent prompt timed out. On ten new starts, “hurry” was initially faster every time. Mean speed in the first 50 movements was 6.66 vs 6.21 cm/s. The whole-episode ordering reversed to 2.30 vs 4.16 cm/s. The unmodified command succeeded 4/10 times, gentle 2/10, hurry 1/10 and steady 0/10.

[Source metrics](results/published) · [Our rerun](results/libero/offline.json) · [Fresh controls](results/libero/platonic_intact.json) · [Sampler audit](results/libero/split_audit.json) · [Drawer speeds](results/drawer)

## What reproduced from the original team?

Across **3,600 Direct trials**, all four aggregate scores matched the [SADL release table](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/RESULTS.md) to reported precision. A few training seeds differed on PushT. We verified the downloaded checksums and checked that Direct scored no candidate action sequences.

| Released model | PushT | TwoRoom |
|---|---:|---:|
| Multitask | 771/900 · 85.67% | 900/900 · 100% |
| Single-task | 766/900 · 85.11% | 897/900 · 99.67% |
| Random policy, same starts | 10/300 · 3.3% | 63/300 · 21.0% |

The random row runs the release's evaluator with `policy=random` on the identical 300 starts per task, so TwoRoom grants about a fifth of its credit by chance. INTACT is far above that floor. [600 random outcomes](results/sun/random_policy.csv)

We ran **1,200 more trials** on multitask training seed 3072. For each task, we held the same 300 evaluation slots fixed and swapped either the goal image throughout the rollout or the initial five-action history. The original simulator success test stayed in place.

![PushT success was 85 percent with intact inputs, 61.7 percent after swapping initial history, and 13.7 percent after swapping goal images. TwoRoom scored 100, 100 and 44 percent.](assets/goal-swap.png)

These are continuation tests on dataset starts. They cover two tasks and do not verify the separate four-task mean, real-world transfer, broad multimodal intelligence or a general solution to representation collapse. [All 4,800 Direct outcomes](results/official/trials.csv)

## Check the evidence

Python 3.10 or newer. No network or GPU required to verify the included results.

```bash
git clone https://github.com/leehomyc/jepa-audit.git
cd jepa-audit
python3 verify.py
python3 -m unittest discover -s tests
```

The [reproduction guide](docs/REPRODUCE.md) pins sources and data. The [technical notes](docs/METHOD.md) cover the architecture, controls, split overlap, stopping criteria, limitations and uncertainty. Training and simulator reruns require separate environments. Only one training seed is included for the language experiments. All reported behavior is simulated.

Built on [INTACT](https://arxiv.org/abs/2607.26056), [SADL](https://arxiv.org/abs/2611.21596), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) and [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa). The reference JSON files and adapted routines retain the [upstream notice](docs/LICENSE-open_solved_jepa.txt). Independent work, with no affiliation implied.
