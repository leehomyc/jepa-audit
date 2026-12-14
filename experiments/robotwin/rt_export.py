"""Flatten RoboTwin evaluation records into small CSV/JSON files for the audit repo."""
import csv, glob, json, math, os, sys

root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

# run directory -> (model, demos, start states, goal frames, subgoal offset, actions executed per plan)
RUNS = {
    "INTACT_HO10_S3072": ("HO10", 10, "fresh", "expert_rerun", 25, 25),
    "INTACT_HO50_S3072": ("HO50", 50, "fresh", "expert_rerun", 40, 25),
    "INTACT_HO10_S3072_dstrain": ("HO10", 10, "dataset_train", "dataset", 25, 25),
    "INTACT_HO10_S3072_dsheld": ("HO10", 10, "dataset_heldout", "dataset", 25, 25),
    "INTACT_HO10_S3072_exec5": ("HO10", 10, "fresh", "expert_rerun", 25, 5),
}
cols = ["model", "train_demos", "starts", "goal_frames", "goal", "sub_offset", "exec_actions", "perturb",
        "seed", "success", "error", "steps", "plans", "goal_frame_count", "box_start_z", "box_end_z",
        "box_end_xy_shift_cm", "perturb_step", "perturb_shift_cm"]
rows = []
for run, (model, demos, starts, frames, off, ex) in RUNS.items():
    for f in sorted(glob.glob(f"{root}/{run}/*_shard*.json")):
        d = json.load(open(f))
        for e in d["episodes"]:
            p = e["perturb"]
            moved = isinstance(p, dict) and "to_xy" in p
            bs, be = e["box_start"], e["box_end"]
            ref = p["to_xy"] if moved else bs[:2]
            rows.append(dict(
                model=model, train_demos=demos, starts=starts, goal_frames=frames, goal=d["goal"],
                sub_offset=off if d["goal"] == "sub" else "", exec_actions=ex, perturb=d["perturb"],
                seed=e["seed"], success=int(bool(e["success"])), error=e["error"] or "", steps=e["steps"],
                plans=e["plans"], goal_frame_count=e["expert_frames"],
                box_start_z=round(bs[2], 4), box_end_z=round(be[2], 4),
                box_end_xy_shift_cm=round(100 * math.dist(be[:2], ref), 1),
                perturb_step=p["step"] if moved else "",
                perturb_shift_cm=round(100 * math.dist(p["from_xy"], p["to_xy"]), 1) if moved else ""))
rows.sort(key=lambda r: (r["model"], r["starts"], r["exec_actions"] != 25, r["goal"], r["perturb"], r["seed"]))
with open(f"{out}/episodes.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)

rep = []
for f in sorted(glob.glob(f"{root}/replay/replay_*.json")):
    for e in json.load(open(f))["episodes"]:
        rep.append(dict(episode=e["episode"], seed=e["seed"], success=int(bool(e["success"])),
                        actions=e["actions"], demo_len=e["demo_len"], error=e["error"] or ""))
rep.sort(key=lambda r: r["episode"])
with open(f"{out}/replay.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rep[0])); w.writeheader(); w.writerows(rep)

off = {m: json.load(open(f"{root}/offline_{m}.json"))["summary"] for m in ("HO10", "HO50")}
json.dump({"note": "Mean absolute error of predicted 14-d joint targets against the demonstration, "
                   "first 5 and all 25 steps of each plan; arm = 12 joint dims, gripper = dims 6 and 13. "
                   "hold_* repeats the last executed action. HO50 trains on all 50 demos, so it has no held-out split.",
           "models": off}, open(f"{out}/offline_error.json", "w"), indent=1)

recorded = {r["seed"]: r["demo_len"] for r in rep}
fc = []
for line in open(f"{root}/framecount.log").read().replace("\r", "\n").splitlines():
    if line.startswith('{"seed"'):
        r = json.loads(line)
        fc.append(dict(seed=r["seed"], frames_now=r["frames"], frames_recorded=recorded[r["seed"]],
                       expert_success=int(bool(r["plan_success"] and r["check"]))))
with open(f"{out}/expert_frames.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(fc[0])); w.writeheader(); w.writerows(fc)
print(len(rows), "episodes", len(rep), "replays", len(fc), "frame counts")
