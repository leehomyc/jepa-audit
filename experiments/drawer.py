"""Three fixed prompts from the upstream demo and an unmodified command, ten new starts."""

from pathlib import Path
import argparse
import hashlib
import json
import h5py
import numpy as np
import torch
import eval_mujoco as ev

NAME = "open the middle drawer of the cabinet"
PROMPTS = {
    "gentle": "carefully and gently, " + NAME,
    "steady": "steadily, not too slow, " + NAME,
    "hurry": "hurry, rapidly " + NAME,
    "plain": NAME,
}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prompts", nargs="+", choices=list(PROMPTS), default=list(PROMPTS))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ck = a.runs / "platonic_intact.pt"
    h = hashlib.sha256(ck.read_bytes()).hexdigest()
    device = torch.device("cuda")
    net, payload = ev.load_trained_model(ck, device)
    b = ev.benchmark.get_benchmark_dict()["libero_goal"]()
    task = next(
        b.get_task(i) for i in range(10) if b.get_task(i).language.strip() == NAME
    )
    path = ev.match_hdf5_for_task(task, ev.discover_libero_hdf5s()["libero_goal"])
    with h5py.File(path, "r") as f:
        states = {i: f[f"data/demo_{i}/states"][0] for i in range(34, 44)}
    enc = ev.SigLIPEmbedder(device="cuda")
    text = {k: enc.encode_texts([PROMPTS[k]]).to(device) for k in a.prompts}
    del enc
    torch.cuda.empty_cache()
    env = ev.make_task_env(task)
    try:
        for d, state in states.items():
            for k in a.prompts:
                f = a.out / f"{k}_{d}.json"
                if f.exists():
                    raise FileExistsError(f)
                env.seed(0)
                r = ev.run_closed_loop_episode(
                    env=env,
                    init_state=state,
                    model=net,
                    mode="platonic_intact",
                    proprio_mean=payload["proprio_mean"],
                    proprio_std=payload["proprio_std"],
                    device=device,
                    e_siglip=text[k],
                    max_steps=340,
                    replan_every=5,
                    record_frames=False,
                )
                xyz = r["eef_traj"]
                assert len(xyz) >= 51
                # Always score exactly the first 50 displacements at 20 Hz.
                speeds = np.linalg.norm(np.diff(xyz, axis=0), axis=-1) * 2000
                row = dict(
                    demo=d,
                    prompt=PROMPTS[k],
                    condition=k,
                    success=bool(r["success"]),
                    steps=r["steps"],
                    checkpoint=h,
                    state=hashlib.sha256(state.tobytes()).hexdigest(),
                    initial_xyz_m=xyz[0].tolist(),
                    speed_first50=float(speeds[:50].mean()),
                    speed_full=r["mean_speed_cms"],
                    speeds_cm_s=speeds.tolist(),
                )
                f.write_text(json.dumps(row, allow_nan=False))
                print(
                    d,
                    k,
                    row["success"],
                    row["steps"],
                    round(row["speed_first50"], 2),
                    round(row["speed_full"], 2),
                    flush=True,
                )
    finally:
        env.close()


if __name__ == "__main__":
    main()
