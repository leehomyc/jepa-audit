"""Random-policy floor under the released SADL evaluator (eval/protocol.py, policy=random).

The evaluator draws (episode, start step, goal) from cfg.seed alone, so seeds 0, 1 and 42 give the same
300 starts per task as the checkpoint trials in results/official/trials.csv. verify.py checks this.

Usage: JEPA_WORK=<dir with sun/SADL at 45dc31a and sun/hf/datasets> python random_policy.py out.csv
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

W = Path(os.environ["JEPA_WORK"])
ROOT = W / "sun/SADL"
MODEL = ROOT / "src" / "model"
DATA = W / "sun/hf/datasets"
FILES = dict(pusht="pusht_expert_train.h5", tworoom="tworoom.h5")
out = Path(sys.argv[1]).resolve()
rows = []
for task in ("pusht", "tworoom"):
    for seed in (0, 1, 42):
        work = out.parent / f"random_{task}_seed{seed}"
        cache = work / "cache"
        (cache / "datasets").mkdir(parents=True, exist_ok=True)
        for f in FILES.values():
            link = cache / "datasets" / f
            if not link.exists():
                link.symlink_to(DATA / f)
        (work / "spec.json").write_text(
            json.dumps(
                dict(
                    history=None,
                    no_history_placeholder="nan",
                    action_scaler=None,
                    source_roots=[str(MODEL)],
                )
            )
        )
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("INVERSE_", "INTACT_"))
        }
        env.update(
            MUJOCO_GL="egl",
            PYOPENGL_PLATFORM="egl",
            STABLEWM_HOME=str(cache),
            WANDB_MODE="disabled",
            EVAL_SPEC=str(work / "spec.json"),
            PYTHONPATH=str(MODEL),
        )
        cmd = [
            sys.executable,
            str(ROOT / "eval" / "protocol.py"),
            f"--config-path={MODEL / 'config' / 'eval'}",
            f"--config-name={task}",
            "policy=random",
            "plan_config.receding_horizon=5",
            "eval.num_eval=100",
            f"seed={seed}",
            f"cache_dir={cache}",
            f"output.filename={work / 'evaluation.txt'}",
            "++eval.save_video=false",
            f"hydra.run.dir={work / 'hydra'}",
        ]
        with open(work / "evaluation.log", "w") as log:
            subprocess.run(
                cmd, cwd=MODEL, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        d = json.loads((work / "evaluation.txt.json").read_text())
        # RandomPolicy leaves the sidecar's "episodes" list empty; per-start outcomes are in metrics.
        eps, starts = d["eval_episodes"], d["eval_start_steps"]
        ok = d["metrics"]["episode_successes"]
        assert len(eps) == len(starts) == len(ok) == 100
        for i in range(100):
            rows.append(
                dict(
                    task=task,
                    eval_seed=seed,
                    slot=i,
                    episode=int(eps[i]),
                    start_step=int(starts[i]),
                    success=int(bool(ok[i])),
                )
            )
        print(task, seed, sum(r["success"] for r in rows[-100:]), "/ 100", flush=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
