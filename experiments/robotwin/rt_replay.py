"""Harness check: replay a dataset episode's own joint targets (action[t] = joint_action[t+1], the training
convention) on the seed it was recorded with, through the same env.take_action(qpos) path the policy uses.
If these fail, a policy's failures say nothing about the policy.
Usage: rt_replay.py <piper_clean_50 dir> <first_episode> <n_episodes> <out.json>"""
import json, os, sys, time
import h5py, numpy as np
src, first, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), os.path.abspath(sys.argv[4])
src = os.path.abspath(src)
sys.argv = ["x", "--sock", "none", "--out", "/tmp/none.json", "--seed-dir", "none"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rt_eval.py")).read().split("args, step_lim = load_args")[0])
args, step_lim = load_args("piper_clean")
import importlib
env = getattr(importlib.import_module("envs.handover_block"), "handover_block")()
seeds = [int(s) for s in open(f"{src}/seed.txt").read().split()]
rows = []
for i in range(first, first + n):
    q = h5py.File(f"{src}/data/episode{i}.hdf5", "r")["joint_action/vector"][:]
    t0 = time.time(); err = None
    try:
        env.setup_demo(now_ep_num=i, seed=seeds[i], **args)
        env.step_lim = step_lim
        for t in range(1, len(q)):
            env.take_action(q[t].astype(np.float64), action_type="qpos")
            if env.eval_success:
                break
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    rows.append(dict(episode=i, seed=seeds[i], success=bool(env.eval_success), check_success=bool(env.check_success()),
                     actions=int(env.take_action_cnt), demo_len=len(q), error=err, seconds=round(time.time() - t0, 1)))
    print(json.dumps(rows[-1]), flush=True)
    env.close_env(clear_cache=True)
    json.dump(dict(successes=sum(r["success"] for r in rows), n=len(rows), episodes=rows), open(out, "w"), indent=1)
