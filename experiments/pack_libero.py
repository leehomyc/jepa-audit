"""Validate and package primary and intervention trials from a completed LIBERO run."""

import argparse
import json
import shutil
from pathlib import Path

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
BASE = ["visual_intact", "frame_align", "platonic_intact"]


def read(p):
    return json.loads(p.read_text())


def save(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def collect(base, checks, variants, plate, drawer, out, skip_rollouts=False):
    folder = out / "libero"
    folder.mkdir(parents=True, exist_ok=True)
    published = out / "published"
    published.mkdir(exist_ok=True)
    for filename in [
        "mujoco_closedloop.json",
        "demos_metrics.json",
        "offline_eval.json",
    ]:
        shutil.copyfile(base.parent / "results" / filename, published / filename)
    for f in ["split_audit.json"]:
        shutil.copyfile(checks / f, folder / f)
    shutil.copyfile(base / "demos_metrics.json", folder / "demos.json")
    training = read(base / "train_summary.json")
    offline = read(base / "offline_eval.json")
    for mode in BASE:
        shutil.copyfile(checks / f"runs_{mode}_controls.json", folder / f"{mode}.json")
    for arm in ["no_cka", "no_forward"]:
        d = variants / arm
        shutil.copyfile(
            checks / f"{arm}_platonic_intact_controls.json", folder / f"{arm}.json"
        )
        training[arm] = read(d / "train_summary_platonic_intact.json")[
            "platonic_intact"
        ]
        offline[arm] = read(d / "offline_eval.json")["platonic_intact"]
    for k, model in training.items():
        model.pop("checkpoint", None)
        assert model["history"][-1]["step"] == 2200
        assert (
            model["val_metrics"] == read(folder / (k + ".json"))["training_validation"]
        )
    save(folder / "training.json", training)
    save(folder / "offline.json", offline)
    for name, src in [("plate", plate), ("drawer", drawer)]:
        (out / name).mkdir(exist_ok=True)
        for f in src.glob("*.json"):
            shutil.copyfile(f, out / name / f.name)
    if skip_rollouts:
        return
    rows = []
    for group in ["runs", "no_cka", "no_forward", "swapped"]:
        d = base if group == "runs" else variants / group
        for s in SUITES:
            path = d / f"closedloop_exact_{s}.json"
            summary = read(path)
            raw = [
                json.loads(line)
                for line in path.with_suffix(".jsonl").read_text().splitlines()
            ]
            assert set(summary) == (
                set(BASE) if group == "runs" else {"platonic_intact"}
            )
            for mode, v in summary.items():
                episodes = [r for r in raw if r["mode"] == mode]
                assert v["suites"][s]["n_episodes"] == len(episodes) == 30
                assert (
                    abs(sum(r["success"] for r in episodes) / 30 - v["suites"][s]["sr"])
                    < 1e-8
                )
                for task in v["per_task"]:
                    subset = [r for r in episodes if r["task_id"] == task["task_id"]]
                    assert len(subset) == 3 and all(
                        r["language"] == task["language"] and r["suite"] == s
                        for r in subset
                    )
                    assert (
                        abs(sum(r["success"] for r in subset) / 3 - task["sr"]) < 1e-8
                    )
                for row in episodes:
                    record = dict(row)
                    if group != "runs":
                        record["mode"] = (
                            "wrong_instruction" if group == "swapped" else group
                        )
                    rows.append(record)
    assert len(rows) == 720
    (folder / "rollouts.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="Workspace made by prepare.py libero")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    w = a.root
    repo = w / "open_solved_jepa"
    collect(repo / "runs", w / "checks", repo, w / "pairs", w / "drawer", a.out)
