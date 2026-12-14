"""Recompute the main tables from public, de-identified records. Python 3.10+ standard library."""

import csv
import json
import math
import random
import statistics
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict
from statistics import mean

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
MODES = ("visual_intact", "frame_align", "platonic_intact", "no_cka", "no_forward")


ARMS = (*MODES, "wrong_instruction")


def load(p):
    return json.loads(p.read_text())


def pct(k, n):
    return round(100 * k / n, 3)


def paired(a, b):
    assert a.keys() == b.keys()
    x = sum(a[k] and not b[k] for k in a)
    y = sum(b[k] and not a[k] for k in a)
    p = min(
        1, 2 * sum(math.comb(x + y, i) for i in range(min(x, y) + 1)) / 2 ** (x + y)
    )
    return dict(
        n=len(a),
        first_only=x,
        second_only=y,
        delta_pp=pct(x - y, len(a)),
        mcnemar_p=float(f"{p:.6g}"),
    )


def task_bootstrap(groups):
    # Resample 10 tasks within each of four fixed suites, keeping all starts paired.
    rng = random.Random(3072)
    assert sorted(groups) == sorted(SUITES) and all(
        len(v) == 10 for v in groups.values()
    )
    samples = sorted(
        sum(sum(rng.choices(groups[s], k=10)) for s in SUITES) / 40
        for _ in range(10000)
    )
    return [round(samples[249], 5), round(samples[9749], 5)]


def official():
    tab = defaultdict(dict)
    keymap = {}
    with open(R / "official/trials.csv") as f:
        for r in csv.DictReader(f):
            k = (r["training"], r["task"], int(r["train_seed"]), r["condition"])
            i = (int(r["eval_seed"]), int(r["slot"]))
            v = (int(r["episode"]), int(r["start_step"]), int(r["pad"]))
            assert keymap.setdefault((r["task"], i), v) == v
            assert i not in tab[k] and r["success"] in ("0", "1")
            tab[k][i] = int(r["success"])
    assert len(tab) == 16
    assert all(
        set(t) == {(s, j) for s in [0, 1, 42] for j in range(100)} for t in tab.values()
    )
    res = {}
    for task in ["pusht", "tworoom"]:
        d = res[task] = {}
        for fam in ["four_task", "single_task"]:
            runs = [
                sum(tab[fam, task, s, "intact"].values()) for s in [3072, 3073, 3074]
            ]
            d[fam] = dict(
                successes=runs,
                n=900,
                rate=pct(sum(runs), 900),
                seed_sd_pp=round(statistics.stdev(runs) / 3, 3),
            )
        a = tab["four_task", task, 3072, "intact"]
        d["paired"] = {
            "intact": dict(
                successes=sum(a.values()), n=300, rate=pct(sum(a.values()), 300)
            )
        }
        for cond in ["goal", "history"]:
            b = tab["four_task", task, 3072, cond]
            d["paired"][cond] = dict(
                successes=sum(b.values()),
                rate=pct(sum(b.values()), 300),
                **paired(a, b),
            )
        d["unique_start_pairs"] = len(
            set(v[:2] for (s, _), v in keymap.items() if s == task)
        )
    return res


def libero():
    pairs = defaultdict(dict)
    states = {}
    swaps = {}
    latencies = defaultdict(list)
    for line in (R / "libero/rollouts.jsonl").read_text().splitlines():
        r = json.loads(line)
        k = r["suite"], r["task_id"], r["demo"]
        assert states.setdefault(k, (r["state"], r["language"])) == (
            r["state"],
            r["language"],
        )
        assert (
            r["mode"] in ARMS
            and k not in pairs[r["mode"]]
            and isinstance(r["success"], bool)
        )
        if r["mode"] == "wrong_instruction":
            swaps[k] = r["supplied_instruction"]
        pairs[r["mode"]][k] = int(r["success"])
        latencies[r["mode"]].append(r["latency_ms"])
    assert set(pairs) == set(ARMS)
    assert len(swaps) == 120
    for (s, i, d), prompt in swaps.items():
        assert prompt == states[(s, (i + 5) % 10, d)][1].strip()
        assert prompt != states[(s, i, d)][1].strip()
    assert set(states) == {
        (s, i, d) for s in SUITES for i in range(10) for d in range(20, 23)
    }
    out = {}
    for m in ARMS:
        t = pairs[m]
        assert t.keys() == states.keys()
        counts = [sum(v for k, v in t.items() if k[0] == s) for s in SUITES]
        out[m] = dict(
            suite_successes=counts,
            total=sum(counts),
            n=120,
            rate=pct(sum(counts), 120),
            mean_plan_ms=round(mean(latencies[m]), 2),
        )
        if m != "platonic_intact":
            a = pairs["platonic_intact"]
            diffs = {
                s: [
                    100 * mean(a[s, i, d] - t[s, i, d] for d in range(20, 23))
                    for i in range(10)
                ]
                for s in SUITES
            }
            out[m]["full_minus_this_pp"] = pct(sum(a.values()) - sum(t.values()), 120)
            out[m]["task_bootstrap95_pp"] = task_bootstrap(diffs)
            out[m]["full_only"] = sum(a[k] and not t[k] for k in a)
            out[m]["this_only"] = sum(t[k] and not a[k] for k in a)
    return out


def controls():
    out = {}
    for mode in MODES:
        v = load(R / "libero" / f"{mode}.json")
        assert v["mode"] == ("platonic_intact" if mode in MODES[3:] else mode)
        rows = v["matched"]["episodes"]
        assert len(rows) == 160 and {
            (r["suite"], r["task"], r["demo"]) for r in rows
        } == {
            (s, i, f"demo_{d}")
            for s in SUITES
            for i in range(10)
            for d in range(30, 34)
        }
        agg = v["matched"]["all"]
        for k, value in agg.items():
            assert math.isclose(value, mean(r[k] for r in rows), abs_tol=1e-7)
        out[mode] = dict(
            alignment=v["alignment"],
            mae=agg["mae"],
            no_history=agg["no_history_mae"],
            no_intent=agg["no_intent_mae"],
        )
        if mode == "visual_intact":
            continue
        for r in rows:
            errs = r["candidate_maes"]
            assert len(errs) == 10 and abs(r["mae"] - errs[r["task"]]) < 1e-6
            assert abs(r["wrong_mae"] - (sum(errs) - r["mae"]) / 9) < 1e-6
            assert int(r["best_instruction"]) == int(errs.index(min(errs)) == r["task"])
        by_task = {
            s: [
                mean(
                    r["wrong_minus_correct"]
                    for r in rows
                    if r["suite"] == s and r["task"] == i
                )
                for i in range(10)
            ]
            for s in SUITES
        }
        ad = v["adverbs"]
        rev = v["reversal"]
        assert ad["num_trials"] == 160
        n = sum(x["n"] for x in rev["categories"].values())
        count = sum(
            round(x["n"] * x["motor_reversal_rate"]) for x in rev["categories"].values()
        )
        assert abs(count / n - rev["overall_motor_reversal_rate"]) < 1e-7
        out[mode].update(
            wrong=agg["wrong_mae"],
            wrong_delta=agg["wrong_minus_correct"],
            delta95=task_bootstrap(by_task),
            best=sum(int(r["best_instruction"]) for r in rows),
            reversed=count,
            reversal_n=n,
            adverbs=round(ad["unseen_adverb_scaling_accuracy"] * 160),
            speed_ratio=ad["mean_fast_to_slow_motor_speed_ratio"],
        )
    src = load(R / "libero/split_audit.json")
    assert all(
        t["from_train"] == sum(i < 20 for _, i, _ in t["selected"])
        for t in src["reversal"].values()
    )
    out["reference_train_windows"] = sum(
        t["from_train"] for t in src["reversal"].values()
    )
    return out


def plate():
    out = {}
    rows = {}
    for d in [20, *range(34, 44)]:
        v = load(R / "plate" / f"pair_{d:02d}.json")
        assert (
            v["demo"] == d
            and v["checkpoint"] == load(R / "libero/platonic_intact.json")["sha256"]
        )
        assert max(v["pre_switch_max_diff_m"], v["pre_switch_max_diff_actions"]) < 1e-6
        rows[d] = {}
        for arm in ["push", "pull"]:
            x = v[arm]["xyz_m_hand_then_plate"]
            assert len(x) == 172
            r = {}
            for j, k in [(1, "hand"), (4, "plate")]:
                fwd = 100 * (x[106][j] - x[0][j])
                back = 100 * (x[106][j] - x[171][j])
                assert abs(back - v[arm][k + "_return_cm"]) < 1e-6
                r[k] = back
                r[k + "_return"] = bool(fwd >= 2 and back >= 2)
                assert r[k + "_return"] == v[arm][k + "_returns_2cm"]
                r[k + "_advanced"] = bool(fwd >= 2)
            rows[d][arm] = r
        assert all(
            max(abs(a - b) for a, b in zip(u, w)) < 1e-6
            for u, w in zip(
                v["push"]["xyz_m_hand_then_plate"][:111],
                v["pull"]["xyz_m_hand_then_plate"][:111],
            )
        )
    out["demo20"] = rows.pop(20)
    for arm in ["push", "pull"]:
        out[arm] = {
            k: (
                round(mean(r[arm][k] for r in rows.values()), 4)
                if k in ["hand", "plate"]
                else sum(r[arm][k] for r in rows.values())
            )
            for k in rows[34][arm]
        }
    out["additional_return_cm"] = {
        k: round(mean(r["pull"][k] - r["push"][k] for r in rows.values()), 4)
        for k in ["hand", "plate"]
    }
    return out


def drawer():
    checkpoint = load(R / "libero/platonic_intact.json")["sha256"]
    out = {}
    states = {}
    speeds = {}
    for label in ["gentle", "steady", "hurry", "plain"]:
        batch = []
        for d in range(34, 44):
            r = load(R / "drawer" / f"{label}_{d}.json")
            assert (
                r["condition"] == label
                and r["demo"] == d
                and r["checkpoint"] == checkpoint
            )
            assert states.setdefault(d, r["state"]) == r["state"]
            s = r["speeds_cm_s"]
            assert len(s) == r["steps"] - 1 and len(s) >= 50
            assert abs(mean(s[:50]) - r["speed_first50"]) < 1e-4
            assert abs(mean(s) - r["speed_full"]) < 1e-4
            batch.append(r)
        speeds[label] = [r["speed_first50"] for r in batch]
        out[label] = dict(
            n=10,
            success=sum(r["success"] for r in batch),
            first50=round(mean(speeds[label]), 4),
            full=round(mean(r["speed_full"] for r in batch), 4),
        )
    out["hurry_beats_gentle_50"] = sum(
        a > b for a, b in zip(speeds["hurry"], speeds["gentle"])
    )
    return out


def baselines():
    # Random-policy floor on the official starts, and trivial predictors for the offline cosine.
    starts, intact = {}, defaultdict(dict)
    with open(R / "official/trials.csv") as f:
        for r in csv.DictReader(f):
            i = (r["task"], int(r["eval_seed"]), int(r["slot"]))
            starts[i] = (int(r["episode"]), int(r["start_step"]))
            if r["training"] == "four_task" and r["condition"] == "intact":
                intact[int(r["train_seed"])][i] = int(r["success"])
    rnd = {}
    with open(R / "sun/random_policy.csv") as f:
        for r in csv.DictReader(f):
            i = (r["task"], int(r["eval_seed"]), int(r["slot"]))
            assert starts[i] == (int(r["episode"]), int(r["start_step"])), i
            assert i not in rnd and r["success"] in ("0", "1")
            rnd[i] = int(r["success"])
    assert len(rnd) == 600
    out = {"random_policy": {}}
    for task in ["pusht", "tworoom"]:
        keys = [i for i in rnd if i[0] == task]
        k = sum(rnd[i] for i in keys)
        both = sum(rnd[i] and intact[3072][i] for i in keys)
        out["random_policy"][task] = dict(
            successes=k,
            n=300,
            rate=pct(k, 300),
            by_eval_seed=[sum(rnd[i] for i in keys if i[1] == s) for s in [0, 1, 42]],
            also_solved_by_seed_3072=both,
        )
    tb = load(R / "libero/trivial_baselines.json")["modes"]
    off = load(R / "libero/offline.json")
    out["offline_cosine"] = {}
    for m in ["visual_intact", "frame_align", "platonic_intact"]:
        t = tb[m]
        assert abs(t["model"] - off[m]["alignment"]["val_tangent_cos"]) < 1e-4, m
        assert t["n_transitions"] == 960
        out["offline_cosine"][m] = dict(
            model=t["model"],
            momentum=t["momentum"],
            instruction_mean=t["instruction_mean"],
            constant_mean=t["constant_mean"],
            margin_over_momentum=round(t["model"] - t["momentum"], 5),
        )
    return out


def robotwin():
    # Sun's released INTACT trained on RoboTwin handover demos; every rollout and control.
    with open(R / "robotwin/episodes.csv") as f:
        eps = list(csv.DictReader(f))
    cells = defaultdict(list)
    for r in eps:
        assert r["success"] in ("0", "1") and r["error"] == "" and r["steps"] == "800", r
        cells[(r["model"], r["starts"], r["exec_actions"], r["goal"], r["perturb"])].append(r)
    out = {"cells": {}}
    for k, rows in sorted(cells.items()):
        seeds = [r["seed"] for r in rows]
        assert len(seeds) == len(set(seeds)), k
        if k[4] == "move":
            assert all(r["perturb_step"] == "30" and float(r["perturb_shift_cm"]) >= 8 for r in rows)
        out["cells"]["/".join(k)] = dict(
            n=len(rows),
            successes=sum(int(r["success"]) for r in rows),
            tipped=sum(float(r["box_end_z"]) < 0.8 for r in rows),
        )
    fresh = {k: {r["seed"] for r in v} for k, v in cells.items() if k[1] == "fresh"}
    assert len(set(map(frozenset, fresh.values()))) == 1, "fresh cells must share one seed set"
    out["rollouts"] = len(eps)
    out["successes"] = sum(int(r["success"]) for r in eps)
    out["fresh_seeds"] = len(next(iter(fresh.values())))
    with open(R / "robotwin/replay.csv") as f:
        rep = list(csv.DictReader(f))
    out["expert_replay"] = dict(n=len(rep), successes=sum(int(r["success"]) for r in rep))
    off = load(R / "robotwin/offline_error.json")["models"]
    out["offline_gripper_25"] = {
        f"{m}/{k}": dict(model=v["model_grip25"], hold=v["hold_grip25"])
        for m, d in off.items()
        for k, v in d.items()
    }
    out["offline_arm_25"] = {
        f"{m}/{k}": dict(model=v["model_arm25"], hold=v["hold_arm25"])
        for m, d in off.items()
        for k, v in d.items()
    }
    with open(R / "robotwin/expert_frames.csv") as f:
        out["expert_frames_now_vs_recorded"] = [
            [int(r["seed"]), int(r["frames_now"]), int(r["frames_recorded"])] for r in csv.DictReader(f)
        ]
    return out


def all_results():
    return dict(
        official=official(),
        libero=libero(),
        controls=controls(),
        plate=plate(),
        drawer=drawer(),
        baselines=baselines(),
        robotwin=robotwin(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--write", action="store_true", help="Refresh summary after collecting new runs"
    )
    a = p.parse_args()
    if not a.write:
        for line in (R / "SHA256SUMS").read_text().splitlines():
            h, name = line.split("  ", 1)
            assert hashlib.sha256((R / name).read_bytes()).hexdigest() == h, name
    metrics = all_results()
    target = R / "summary.json"
    if a.write:
        target.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        (R / "SHA256SUMS").write_text(
            "".join(
                hashlib.sha256(path.read_bytes()).hexdigest()
                + "  "
                + path.relative_to(R).as_posix()
                + "\n"
                for path in sorted(R.rglob("*"))
                if path.is_file() and path.name not in ("SHA256SUMS", ".DS_Store")
            )
        )
    else:
        assert metrics == load(target), "Checked data do not reproduce summary"
    for t, d in metrics["official"].items():
        print(
            t,
            d["four_task"]["rate"],
            "% multi-task,",
            d["single_task"]["rate"],
            "% single-task",
        )
    for m, d in metrics["libero"].items():
        print(m, d["total"], "/ 120", d["rate"], "%")
    for t, d in metrics["baselines"]["random_policy"].items():
        print(t, "random policy", d["successes"], "/ 300", d["rate"], "%")
    rt = metrics["robotwin"]
    print("RoboTwin handover", rt["successes"], "/", rt["rollouts"], "rollouts; expert replay",
          rt["expert_replay"]["successes"], "/", rt["expert_replay"]["n"])
    print("Paired hand and plate checks", metrics["plate"])
    print(
        "Verified 4,800 Direct trials, 600 random-policy trials, 138 RoboTwin rollouts plus 10 expert replays, 720 LIBERO rollouts, 5 x 160 offline episodes plus 11 plate pairs and 40 drawer rollouts."
    )
