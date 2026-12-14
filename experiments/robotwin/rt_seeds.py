"""Find expert-solvable RoboTwin handover_block seeds (piper pair) and cache the expert's head-camera frames
(captured every 15 sim steps, like the training data) for use as goal images. RoboTwin's own eval also requires
an expert success before an episode counts. Usage: rt_seeds.py <worker> <n_workers> <attempts_per_worker> <out_dir>"""
import sys, time, json, os, numpy as np
w, nw, K, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
out = os.path.abspath(out)  # The shared evaluator changes the working directory.
sys.argv = ["x", "--sock", "none", "--out", "/tmp/none.json", "--seed-dir", "none"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rt_eval.py")).read().split("args, step_lim = load_args")[0])
args, step_lim = load_args("piper_clean")
import importlib
env = getattr(importlib.import_module("envs.handover_block"), "handover_block")()
os.makedirs(out, exist_ok=True)
for k in range(K):
    seed = 100001 + w + nw * k
    if os.path.exists(f"{out}/seed{seed}.npz") or os.path.exists(f"{out}/seed{seed}.fail"):
        continue
    frames, t0, ok, err = [], time.time(), False, None
    try:
        env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
        env._take_picture = lambda: frames.append(head(env))
        box0, tgt = np.array(env.box.get_pose().p), np.array(env.target_box.get_pose().p)
        env.play_once(); ok = bool(env.plan_success and env.check_success())
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    env.__dict__.pop("_take_picture", None)
    try: env.close_env(clear_cache=(k % 5 == 4))
    except Exception: pass
    if ok and len(frames) >= 10:
        np.savez_compressed(f"{out}/seed{seed}.npz", frames=np.stack(frames), box0=box0, target=tgt)
    else:
        open(f"{out}/seed{seed}.fail", "w").write(json.dumps(dict(ok=ok, frames=len(frames), err=err)))
    print(json.dumps(dict(seed=seed, ok=ok, frames=len(frames), sec=round(time.time() - t0, 1), err=err)), flush=True)
