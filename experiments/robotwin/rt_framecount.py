"""Count expert frames on dataset seeds with the same capture hook as rt_seeds.py, to compare with the dataset."""
import sys, os, json, time
seeds = [int(s) for s in sys.argv[1].split(",")]
sys.argv = ["x", "--sock", "none", "--out", "/tmp/none.json", "--seed-dir", "none"]
exec(open(os.path.join(os.environ["JEPA_WORK"], "sun/rt_eval.py")).read().split("args, step_lim = load_args")[0])
args, step_lim = load_args("piper_clean")
import importlib
env = getattr(importlib.import_module("envs.handover_block"), "handover_block")()
for seed in seeds:
    frames = []; t0 = time.time()
    env.setup_demo(now_ep_num=0, seed=seed, **args)
    env._take_picture = lambda: frames.append(1)
    env.play_once()
    print(json.dumps(dict(seed=seed, frames=len(frames), plan_success=bool(env.plan_success), check=bool(env.check_success()), sec=round(time.time() - t0))), flush=True)
    del env._take_picture
    env.close_env(clear_cache=True)
