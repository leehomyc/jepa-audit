"""Extract public, matchable episode data. Abort if protocol, coverage or counts differ."""

import argparse
import csv
import json
import re
from pathlib import Path


def pack(roots, dest, partial=False):
    episodes = []
    checks = {}
    files = {}
    for root in roots:
        for path in sorted(root.glob("*.json")):
            standard = re.fullmatch(
                r"direct_(four_task|single_task)_(pusht|tworoom)_s(307[234])", path.stem
            )
            perturbed = re.fullmatch(r"(pusht|tworoom)_(goal|history)", path.stem)
            if not standard and not perturbed:
                continue
            if standard:
                variant, task, train = standard.groups()
                condition = "intact"
            else:
                task, condition = perturbed.groups()
                variant = "four_task"
                train = "3072"
            info = json.loads(path.read_text())
            assert info["task"] == task and info["planner"] == "direct"
            assert info["checkpoint"].endswith(f"/{variant}/seed{train}/{task}")
            assert [r["seed"] for r in info["seeds"]] == [0, 1, 42]
            for run in info["seeds"]:
                seed = run["seed"]
                side = path.parent / f"{path.stem}_seed{seed}" / "evaluation.txt.json"
                obj = json.loads(side.read_text())
                assert obj["num_eval"] == len(obj["episodes"]) == run["episodes"] == 100
                assert (
                    obj["seed"] == seed
                    and obj["goal_offset_steps"] == 25
                    and obj["eval_budget"] == 50
                )
                assert obj["action_block"] == 5 and obj["receding_horizon"] == 5
                assert (
                    obj["episode_split"] is None
                    and obj["episode_split_manifest"] is None
                )
                assert obj["action_history_protocol"]["mode"] == "expert_continuation"
                assert (
                    obj["action_history_protocol"]["current_dataset_row_action_used"]
                    is False
                )
                assert obj["action_history_protocol"]["target_action_visible"] is False
                tr = obj["solver_trace"]
                assert (
                    tr["installed"]
                    and tr["candidate_sequences"]
                    == tr["get_cost_calls"]
                    == tr["candidate_action_steps"]
                    == 0
                )
                assert sum(e["success"] for e in obj["episodes"]) == run["successes"]
                ident = (variant, task, train, condition, seed)
                assert ident not in files
                files[ident] = run["successes"]
                for i, e in enumerate(obj["episodes"]):
                    assert (
                        i == e["env"]
                        and obj["eval_episodes"][i] == e["episode"]
                        and obj["eval_start_steps"][i] == e["start_step"]
                    )
                    key = (task, seed, i)
                    val = (e["episode"], e["start_step"], e["padded_slots"])
                    assert checks.setdefault(key, val) == val, ("unpaired", ident, key)
                    episodes.append((*ident, i, *val, int(e["success"])))
    if not partial:
        assert len(files) == 48 and len(episodes) == 4800
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("w", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(
            [
                "training",
                "task",
                "train_seed",
                "condition",
                "eval_seed",
                "slot",
                "episode",
                "start_step",
                "pad",
                "success",
            ]
        )
        w.writerows(sorted(episodes))
    print(len(episodes), "trials with validated Direct traces and matched starts")
    for cond in sorted(set(k[:4] for k in files)):
        v = [files[(*cond, seed)] for seed in (0, 1, 42)]
        print(*cond, v, sum(v))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    pack(a.inputs, a.out, a.partial)
