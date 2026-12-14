# Reproducing the checks

## Verify the included results on a laptop

Run the following from the root of the repository with Python 3.10 or later. These commands use the standard library and need no GPU or network.

```bash
python3 verify.py
python3 -m unittest discover -s tests
```

The verifier checks SHA-256 hashes of the included data, checks matched episode identifiers, recomputes the aggregate rates, failed and successful pairs, task bootstrap intervals, command errors and both physical tests. It cannot audit model weights or pixels from the exported summaries alone. Independent reruns use the two separate environments below.

## Official Direct planner

Use Linux, Python 3.10, NVIDIA CUDA and a fresh directory. The two datasets total about 59 GB in decimal units. Run the commands from this repository. Choose an empty scratch path with adequate storage. The first download includes only the named tasks. Full training of the original four-task models is outside this check.

```bash
export SCRATCH=/path/to/scratch
python3.10 -m venv "$SCRATCH/direct-env"
source "$SCRATCH/direct-env/bin/activate"
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install huggingface-hub PyYAML
python experiments/prepare.py official "$SCRATCH/direct"
python -m pip install -r "$SCRATCH/direct/SADL/requirements.txt"
GPU=0 bash experiments/run_official.sh "$SCRATCH/direct"
deactivate
```

The release used the original evaluator for Direct runs and an isolated copy for interventions. The packer matches all 100 slots across each evaluation seed, validates the original success counts, traces and episode metadata, then writes `scores/trials.csv`. The packer excludes exploratory smoke tests and random-policy runs. The separate random-policy extractor reads `metrics.episode_successes` because the random policy leaves `episodes` empty. The package includes independently verifiable per-trial identifiers, with machine-specific paths removed.

## Language reconstruction and ablations

Use a separate environment. MuJoCo requires a working EGL driver, OpenGL libraries and the system DejaVu Sans fonts for the labeled pair animation. Allow roughly 40 GB for the dataset, downloaded model inputs and outputs plus the Python environment. The script runs the jobs sequentially. The reported experiment ran independent jobs concurrently on H100 PCIe GPUs. It uses pretrained SigLIP and ResNet-18 weights and fine-tunes the vision trunk.

```bash
python3.10 -m venv "$SCRATCH/libero-env"
source "$SCRATCH/libero-env/bin/activate"
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r experiments/libero-requirements.txt
python experiments/prepare.py libero "$SCRATCH/libero"
GPU=0 bash experiments/run_libero.sh "$SCRATCH/libero"
python experiments/pack_libero.py "$SCRATCH/libero" --out "$SCRATCH/recomputed"
deactivate
```

Review the outputs in scratch before comparing to the checked-in snapshot. To compute a new summary without changing the snapshot, copy `verify.py` into an empty folder, copy the contents of `$SCRATCH/recomputed` to its `results` subdirectory, and add the generated `trials.csv` under `results/official`. Also supply `results/sun/random_policy.csv` and `results/libero/trivial_baselines.json` from the checks below. Run that copy of `verify.py --write`. Match the actual evaluator results, not rounded README percentages. Exact agreement is not guaranteed across devices and library builds. The upstream trainer seeds Python, NumPy and Torch but does not force deterministic kernels. We have tested the underlying experiments on the run machine and checked the packaged data locally. We have not tested a full fresh install on a second host.

## Announcement checks

The random-policy floor reruns the release's evaluator with `policy=random` on evaluation seeds 0, 1 and 42 ([random_policy.py](../experiments/sun/random_policy.py), in the Direct environment above, with `JEPA_WORK` pointing at the same SADL checkout and datasets via `ln -s "$SCRATCH/direct" "$SCRATCH/sun"` and `export JEPA_WORK="$SCRATCH"`). The trivial cosine predictors run from the `open_solved_jepa` checkout on its trained checkpoints ([trivial_baselines.py](../experiments/trivial_baselines.py)). The RoboTwin retraining needs its own two environments, described in [experiments/robotwin](../experiments/robotwin/README.md).

## Pinned inputs and attribution

| Input | Revision |
|---|---|
| [SADL code and results](https://github.com/zju3dv/SADL) | `45dc31a0c7019231932fe28dce28d49037a8cdda` |
| [Official weights and datasets](https://huggingface.co/DavidSunok/SADL) | `d44b6a05eeebe8e6c3440f038cb549b058c8c156` |
| [Independent reproduction](https://github.com/vanwayplus/open_solved_jepa) | `06d9d051a2b2f953822b526c07afe4f863726a92` |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | `8f1084e3132a39270c3a13ebe37270a43ece2a01` |
| [LIBERO demonstrations](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) | `f13aa24a3da8c43c7225569f28c562979fa0e35a` |
| [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) | `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` |
| [ResNet-18](https://huggingface.co/timm/resnet18.a1_in1k) | `491b427b45c94c7fb0e78b5474cc919aff584bbf` |

The three JSON files in `results/published` are the community repository's comparison values. See its [MIT notice](LICENSE-open_solved_jepa.txt) for the reference metrics and adapted evaluation routines. The videos here come from our runs in LIBERO simulation. Model inputs, datasets and simulator assets remain under their respective terms. We do not bundle weights, training demonstrations or third-party source trees. The original research sources are [INTACT](https://arxiv.org/abs/2607.26056), [SADL](https://arxiv.org/abs/2611.21596), [LIBERO](https://arxiv.org/abs/2306.03310) and the [independent reconstruction report](https://github.com/vanwayplus/open_solved_jepa/blob/06d9d051a2b2f953822b526c07afe4f863726a92/docs/TECHNICAL_REPORT.md).
