"""Paired LIBERO counterfactual. Run inside the pinned community repo with src on PYTHONPATH."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import h5py
import eval_mujoco as ev
from PIL import Image, ImageDraw, ImageFont

PUSH = "push the plate to the front of the stove"
PULL = "pull the plate back from the stove"
# Fixed schedule. Report demo 20 (published demo start) separately.
AT = 106
END = AT + 65
IDS = [20] + list(range(34, 44))


def record(obs):
    return np.r_[obs["robot0_eef_pos"], obs["plate_1_pos"]].copy()


@torch.inference_mode()
def run(env, initial, net, mode, p, text, change, capture):
    env.seed(0)
    env.reset()
    ev.reset_env_done(env)
    obs = env.set_init_state(initial)
    ev.reset_env_done(env)
    for _ in range(3):
        obs, *_ = env.step(np.zeros(7, dtype=np.float64))
    seq = [record(obs)]
    frames = []
    actions = []
    hits = []
    for t in range(END):
        if capture and t % 2 == 0:
            frames.append(obs["agentview_image"][::-1].copy())
        if t % 5 == 0:
            x = [
                torch.from_numpy(obs[k].transpose(2, 0, 1).copy()[None])
                for k in ("agentview_image", "robot0_eye_in_hand_image")
            ]
            pr = (
                (ev.extract_proprio_from_env_obs(obs) - p["proprio_mean"])
                / p["proprio_std"]
            )[None]
            pa = (
                np.array(actions[-5:], np.float32).reshape(1, 35)
                if t
                else np.zeros((1, 35), "float32")
            )
            k = int(change and t >= AT)
            plan = net.act_direct(
                *x,
                torch.from_numpy(pr),
                torch.from_numpy(pa),
                mode=mode,
                e_siglip=text[k : k + 1],
            )[0][0].numpy()
            assert np.isfinite(plan).all()
        a = plan[t % 5].astype(np.float64)
        actions.append(a)
        ev.reset_env_done(env)
        obs, *_ = env.step(a)
        seq.append(record(obs))
        if env.check_success():
            hits.append(t + 1)
    v = np.array(seq)
    post = (v[-1] - v[AT]) * 100
    pre = (v[AT] - v[0]) * 100
    res = dict(
        hand_forward_cm=pre[1],
        plate_forward_cm=pre[4],
        hand_return_cm=-post[1],
        plate_return_cm=-post[4],
        hand_dot_m2=float(pre[:3] @ post[:3]) / 1e4,
        plate_returns_2cm=bool(pre[4] >= 2 and -post[4] >= 2),
        hand_returns_2cm=bool(pre[1] >= 2 and -post[1] >= 2),
        first_push_success=hits[0] if hits else None,
        xyz_m_hand_then_plate=v.tolist(),
    )
    return res, np.asarray(actions), frames


def render(path, arms):
    def font(size, bold=True):
        return ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )

    panels = []
    for i in range(len(arms[0][2])):
        t = i * 2
        im = Image.new("RGB", (800, 556), "#0C1C27")
        draw = ImageDraw.Draw(im)
        draw.text(
            (14, 12), "Does the plate follow the hand?", font=font(27), fill="white"
        )
        draw.text(
            (781, 18),
            f"LIBERO   /   {t:03d}",
            font=font(15),
            fill="#BBCCD7",
            anchor="ra",
        )
        for k, (r, _, frames) in enumerate(arms):
            x = 12 + 392 * k
            col = ["#89CCFF", "#FFBB6D"][k]
            im.paste(
                Image.fromarray(frames[i]).resize((384, 384), Image.Resampling.BICUBIC),
                (x, 91),
            )
            draw.text(
                (x, 55),
                (
                    "Keep pushing"
                    if not k
                    else (
                        "Switch to pull" if t >= AT else "Push, then pull at step 106"
                    )
                ),
                font=font(20),
                fill=col,
            )
            xyz = np.asarray(r["xyz_m_hand_then_plate"])
            d = (xyz[AT] - xyz[t]) * 100 if t >= AT else np.zeros(6)
            draw.text(
                (x, 488),
                f"Hand  {d[1]:+.1f} cm     Plate  {d[4]:+.1f} cm",
                font=font(18),
                fill=col,
            )
        draw.text(
            (12, 525),
            "Return along the table y-axis since step 106. Positive means back. First new plan at step 110.",
            font=font(15, False),
            fill="#D1E0E8",
        )
        panels.append(im)
    panels[0].save(
        path,
        save_all=True,
        append_images=panels[1:],
        duration=[90] * (len(panels) - 1) + [1800],
        loop=0,
        optimize=False,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--mode", default="platonic_intact", choices=["frame_align", "platonic_intact"]
    )
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    ck = args.runs / (args.mode + ".pt")
    digest = hashlib.sha256(ck.read_bytes()).hexdigest()
    model, p = ev.load_trained_model(ck, torch.device("cpu"))
    assert p["mode"] == args.mode
    text = ev.SigLIPEmbedder(device="cpu").encode_texts([PUSH, PULL])
    b = ev.benchmark.get_benchmark_dict()["libero_goal"]()
    task = next(
        b.get_task(i) for i in range(10) if b.get_task(i).language.strip() == PUSH
    )
    path = ev.match_hdf5_for_task(task, ev.discover_libero_hdf5s()["libero_goal"])
    items = []
    for d in ([20] if args.pilot else IDS):
        dest = args.out / ("pair_%02d.json" % d)
        if dest.exists():
            old = json.loads(dest.read_text())
            assert old["checkpoint"] == digest and old["demo"] == d
            items.append(old)
            continue
        with h5py.File(path, "r") as f:
            initial = f[f"data/demo_{d}/states"][0]
        t0 = time.monotonic()
        arms = []
        for change in (False, True):
            env = ev.make_task_env(task)
            try:
                arms.append(
                    run(
                        env,
                        initial,
                        model,
                        args.mode,
                        p,
                        text,
                        change,
                        capture=(d in [20, 34]),
                    )
                )
            finally:
                env.close()
        a, b = arms
        gap = np.max(
            np.abs(
                np.array(a[0]["xyz_m_hand_then_plate"][:111])
                - np.array(b[0]["xyz_m_hand_then_plate"][:111])
            )
        )
        gap_act = np.max(np.abs(a[1][:110] - b[1][:110]))
        assert gap < 1e-6 and gap_act < 1e-6, (gap, gap_act)
        row = dict(
            demo=d,
            mode=args.mode,
            checkpoint=digest,
            pre_switch_max_diff_m=gap,
            pre_switch_max_diff_actions=gap_act,
            push=a[0],
            pull=b[0],
            render=os.environ.get("MUJOCO_GL"),
            inference="cpu",
        )
        if d in [20, 34]:
            render(args.out / ("pair_%02d.gif" % d), arms)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False))
        tmp.replace(dest)
        items.append(row)
        print(
            d,
            round(time.monotonic() - t0, 1),
            "seconds. Hand/plate return cm keep, pull:",
            [
                (round(r["hand_return_cm"], 2), round(r["plate_return_cm"], 2))
                for r, _, _ in arms
            ],
            flush=True,
        )
    print("completed pairs", len(items), flush=True)


if __name__ == "__main__":
    main()
