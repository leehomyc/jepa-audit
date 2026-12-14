# What the announcement itself shows

On December 13, 2026, Junhan Sun ([@DavidSunok47](https://x.com/DavidSunok47/status/2132123317746499813)), first author of INTACT and SADL, posted: "I've completely solved JEPA. A new era—the multimodal era—is coming. I will open-source it." As of December 14 we could not verify a public paper, implementation, checkpoint or dataset for that claim. The rest of this repository tests his released work and an independent language reconstruction. This note covers the material that circulated about the new system itself, and our attempt to rerun the one robot demo in simulation.

We grade each item by source:

- **P**: a primary public artifact, such as a post, paper, repository or model card
- **S**: secondhand material, such as screenshots or video relayed by other accounts or the press; these could be cropped, mistranslated or misattributed
- **O**: our own measurement, with data and code in this repository
- **I**: our inference

## 1. Evidence ledger

| Item | Source | Grade | What it supports |
|---|---|---|---|
| The announcement post, followed by a reply from Yann LeCun | [X](https://x.com/DavidSunok47/status/2132123317746499813) · [reply](https://x.com/ylecun/status/2132212969824227661) | P | The claim exists. It has no content to test |
| A paper titled *Real Intelligence*, with a preview promised "next week" | Replies relayed by the press ([Sohu](https://www.sohu.com/a/1114724896_122189055)) | S | Framing and timeline |
| Group-chat statements: "already scaled", later "let me keep working on it"; "modalities promote each other"; "the whole model space is interpretable" | Screenshots ([1](https://x.com/MaxForAI/status/2132375681342578918), [2](https://x.com/paperpaper886/status/2132378765926040054)) | S | Unverifiable assertions |
| A living-room frame with an instruction and three predicted futures, captioned with a validation cosine of 0.73 and no baseline | Leaked figure ([Sohu](https://www.sohu.com/a/1114724896_122189055)) | S | The only number tied to "multimodal". It concerns human video, not robot control |
| Two robot clips of a bimanual block handover | [@HaoZhang623](https://x.com/HaoZhang623/status/2132403353590100136), who describes them as results the author released | S | Reported hardware behavior, with no model provenance |
| Chat screenshots attached to the clips (below) | Same post | S | A reported description of the training setup |
| INTACT v2 already reports 60% zero-shot sim-to-real on unseen real scenes from visual goals | [arXiv 2607.26056](https://arxiv.org/abs/2607.26056) | P | Sim-to-real transfer of the visual-goal method predates the announcement |

## 2. The one robot demo

**What the clips show.** In an 11-second clip, a person slides a red block across the table. The left arm follows it, grasps and lifts it, and the right arm rises to meet it. The clip ends before the handover finishes. In an 18-second clip, the left arm lifts the block and hands it over in mid-air at about 11 s. The right arm places it on a blue pad at about 15.6 s. Neither clip shows speech, text or an on-screen instruction. The arms are a pair of AgileX PiPER arms with a head-mounted D435 camera.

**What the chat says** (translated). "No agent, no pretraining, no frozen encoder, not even trajectory optimization." "It only saw expert trajectories like RoboTwin's handover_block." "The model is 18M." "In simulation it never saw the block's position change, let alone the block in mid-air." "**No language**" (没有语言). "Ten-plus trajectories in simulation is enough." "Real robot, zero-shot."

**It matches a public simulation task** [I]. RoboTwin 2.0 [`handover_block`](https://github.com/RoboTwin-Platform/RoboTwin) spawns a red 6 × 6 × 20 cm block where the left arm must grasp it, and a blue 10 × 10 cm pad on the right. The scripted expert grasps, lifts, passes the block to the right arm in mid-air and places it on the pad. Success requires the block within 3 cm horizontally and 1 cm vertically of the pad, with the right gripper open. RoboTwin publishes 50 expert episodes of this task on a PiPER pair (`piper_clean_50`).

**Parameter counts for two available configurations** [O]. With 5-step blocks of RoboTwin's 14 joint targets, the SADL release's paper configuration of INTACT (`intact_goal`) has **21.1M** parameters: a 5.5M ViT-Tiny encoder, a 10.8M predictor and a 3.0M actor. The release's smaller shared-core training contract, which we trained below, has 9.1M. [param_count.py](../experiments/sun/param_count.py)

| Statement | Reading [I] |
|---|---|
| "No language" | Taken at face value, the demo cannot support a language or multimodal claim. The clips themselves do not show how the goal was specified |
| "18M" | INTACT-sized |
| "No pretraining, no trajectory optimization" | INTACT's Direct planner: encoder trained from scratch, no candidate search |
| "Only handover_block expert trajectories, ten-plus is enough" | Behavior cloning on a handful of simulated demonstrations |
| "Never saw the block move in simulation" | We interpret this as an external perturbation during execution. Demonstrations necessarily include motion during grasping and handover. A closed loop allows a response to changes but does not guarantee one. |
| "Zero-shot sim-to-real" | Already reported for visual goals in INTACT v2 |

The clips are compatible with a visual-goal policy. Neither the architecture nor the role of language can be determined from the clips. We cannot test sim-to-real transfer without matched hardware.

## 3. Rerunning the demo recipe in simulation [O]

We tested a 9.1M shared-core variant of the released code in RoboTwin. This is an independent simulation experiment. The model in the clips may use a different architecture, data or training procedure.

- **Code.** [`zju3dv/SADL@45dc31a`](https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda), `src/train_mixed.py`, run through a short launcher that registers a `handover` task name. The training contract is the release's own: 4 ranks of 64 for a global batch of 256, synchronized batch norm, SADL 0.01, SIGReg 0.015, cosine learning rate 5e-4, history 3, frameskip 5. We used torch 2.8.0 because the pinned stack fails to compile the encoder under torch 2.6.
- **Data.** `handover_block/piper_clean_50` from RoboTwin 2.0 at commit `1170211`. The input is the head-camera frame resized to 224. The action is the next 14-dimensional joint target, RoboTwin's baseline convention. Two cells: the first 10 demonstrations (1,952 updates) and all 50 (1,931 updates). The legacy JPEG frames decode with red and blue swapped under PIL. We decode them as RoboTwin does, with OpenCV, and checked the colors by eye.
- **Deployment.** As in the release's evaluator: an ImageNet-normalized current frame and goal frame, and the previous five joint targets standardized as one block. The policy plans five blocks with no search, executes all 25 joint targets through RoboTwin's planner, then replans.
- **Episodes.** RoboTwin's protocol: test seeds start at 100001, disjoint from the dataset's seeds. A seed counts only if the scripted expert solves it, which happens for about a quarter of seeds. The limit is 800 steps.
- **Conditions.** *Final goal*: one goal image, the expert's last frame on the same seed. *Subgoal*: the expert's frame a fixed number of captured frames ahead of the current plan's start, held for all 25 joint targets of that plan: 25 frames for the 10-demonstration model and 40 for the 50-demonstration model (see the frame-rate note below). *Moved block*: at step 30, the block is moved at least 8 cm across the table if it has not been lifted.

**Results.** No rollout succeeded. Every cell has 14 unique seeds, the same 14 in all six, 800 steps per episode and no runtime errors. All 28 moved-block episodes were perturbed at step 30, by 8.1 cm or more.

| Demonstrations | Final goal | Subgoal | Moved block |
|---|---:|---:|---:|
| 10 | 0/14 | 0/14 | 0/14 |
| 50 | 0/14 | 0/14 | 0/14 |

**Controls.** Each one tests a reason the policy might fail for reasons other than the policy itself.

| Control | Rules out | Result |
|---|---|---:|
| Recorded joint targets replayed on their recorded seeds, through the same `take_action` path | A broken action path | 10/10 succeed |
| 10-demonstration model on its own 10 training scenes, with the recording's own frames as goals | Goal images from today's expert looking different | 0/10 final, 0/10 subgoal |
| The same on recorded episodes 10 to 19, which it did not train on | | 0/10 final, 0/10 subgoal |
| Replanning after every 5 joint targets instead of 25, on the 14 test seeds | Drift within a long open-loop plan | 0/14 |

Across all 138 rollouts, the block ends tipped over (below 0.80 m; upright is 0.84 m) in 46. We stored the start and end pose of the block, not its full path.

**What the model learned.** We compared each model's 25 predicted joint targets with the demonstration's next 25, every tenth step of each demonstration. The baseline holds the current joints still. Mean absolute error in the dataset's joint-target units; arm is the 12 arm joints, gripper the 2 gripper values:

| Model | Demos scored | Goal | Arm: model / hold | Gripper: model / hold |
|---|---|---|---:|---:|
| 10 demos | its 10 training demos | subgoal | 0.017 / 0.124 | 0.093 / 0.122 |
| 10 demos | its 10 training demos | final | 0.037 / 0.124 | 0.147 / 0.122 |
| 10 demos | held-out demos 10 to 49 | subgoal | 0.078 / 0.123 | 0.108 / 0.123 |
| 10 demos | held-out demos 10 to 49 | final | 0.087 / 0.123 | 0.142 / 0.123 |
| 50 demos | all 50, its training set | subgoal | 0.029 / 0.123 | 0.094 / 0.123 |
| 50 demos | all 50, its training set | final | 0.048 / 0.123 | 0.135 / 0.123 |

Arm motion is learned. Gripper commands are barely better than never moving the gripper, even on training demonstrations, and worse with a final goal. This fits rollouts that move toward the block without completing the grasp.

**Caveats.** One training seed, and the smaller of the two configurations. RoboTwin at `1170211` no longer reproduces the recorded expert's timing: on dataset seeds 5, 8 and 12 the scripted expert now captures 326, 341 and 312 frames, against 207, 203 and 205 in the recording. Test-seed goal images therefore come from a slightly different expert than the training data. The recorded-scene control above removes that difference and still scores zero. We have not run a different policy class, such as RoboTwin's ACT or Diffusion Policy baselines, as a positive control on the same demonstrations. The model in the clips may differ in architecture, data or training.

[episodes.csv](../results/robotwin/episodes.csv) · [replay.csv](../results/robotwin/replay.csv) · [offline_error.json](../results/robotwin/offline_error.json) · [expert_frames.csv](../results/robotwin/expert_frames.csv) · [Scripts](../experiments/robotwin)

## 4. Two floors for the published numbers [O]

**Random policy on the released evaluator.** We ran the release's own evaluator with `policy=random` on evaluation seeds 0, 1 and 42. The 600 starts are identical to the checkpoint trials, which `verify.py` checks. A random policy succeeded on **10/300** PushT starts and **63/300** TwoRoom starts (21.0%). INTACT's 100% on TwoRoom is far above that floor, but about a fifth of TwoRoom's credit is available by chance. The author's own [CLEAR-LeWM](https://davidsunok.github.io/CLEAR-LeWM/) audit makes the same point about this family of evaluators. The goal-swap residual of 132/300 on TwoRoom sits about 23 points above the random floor. [random_policy.csv](../results/sun/random_policy.csv) · [random_policy.py](../experiments/sun/random_policy.py)

**Trivial predictors for the offline cosine.** The reconstruction's 0.73 transition cosine is compared against no baseline in its source. On the same 960 validation transitions and in the same latent space, a predictor that repeats the previous displacement, z<sub>t</sub> − z<sub>t−5</sub>, scores **0.61** with no language. The mean displacement for the same instruction scores 0.18, and the global mean displacement scores 0.12. The language model's margin over momentum is 0.12. The visual-oracle and static-alignment models score *below* their own momentum predictors: 0.33 vs 0.59, and 0.27 vs 0.31. Each model has its own latent space, so cosines are not comparable across rows. The language model's projected states concentrate on about two directions (effective rank 1.98), but its displacements do not (effective rank 26.2, top two directions 29% of variance). [trivial_baselines.json](../results/libero/trivial_baselines.json) · [trivial_baselines.py](../experiments/trivial_baselines.py)

## 5. What would change this assessment

Released code and weights for the language-conditioned model. Results on a standard language benchmark such as LIBERO or CALVIN against vision-language-action baselines. A controlled comparison of static and displacement alignment. Vision-only against vision-plus-text training, for the claim that modalities help each other. If the promised release contains these, the same checks can be rerun on it.
