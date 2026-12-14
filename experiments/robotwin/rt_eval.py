"""Closed-loop RoboTwin 2.0 handover_block (piper pair, clean table) evaluation of Sun's INTACT model.
Episode/seed protocol mirrors RoboTwin's scripts/eval_policy_xpolicylab.py: seeds from 100000*(1+seed), an expert
check (play_once must succeed) before each counted episode, step limit from _eval_step_limit.yml (800), success =
env.eval_success (block within 3 cm xy / 1 cm z of the pad, right gripper open).
Goal images come from the same-seed expert rollout (captured every 15 sim steps, like the training data):
  --goal final : one goal image, the expert's last frame (block on pad)
  --goal sub   : time-indexed oracle subgoal, expert frame t+offset (LeWM-style 'goal k steps ahead')
--perturb move : teleport the block to a new table position (>=8 cm away) at action step --perturb-at, if it is
                 still on the table (tests the 'never saw the block move in sim' claim)."""
import argparse, json, os, sys, time
from multiprocessing.connection import Client
import numpy as np, yaml, cv2
from PIL import Image

ROOT = os.path.join(os.environ["JEPA_WORK"], "robotwin/RoboTwin")
os.chdir(ROOT)
for p in (ROOT, ROOT + "/scripts", ROOT + "/description/utils"):
    sys.path.insert(0, p)
import sapien
from envs import CONFIGS_PATH
from envs.utils.create_actor import UnStableError

ap = argparse.ArgumentParser()
ap.add_argument("--sock", required=True); ap.add_argument("--n", type=int, default=50)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--goal", choices=["final", "sub"], default="final")
ap.add_argument("--sub-offset", type=int, default=25); ap.add_argument("--exec-actions", type=int, default=25); ap.add_argument("--perturb", choices=["none", "move"], default="none")
ap.add_argument("--perturb-at", type=int, default=30); ap.add_argument("--out", required=True)
ap.add_argument("--videos", type=int, default=0); ap.add_argument("--seed-dir", required=True); ap.add_argument("--seed-list", default=None); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--task-config", default="piper_clean")
a = ap.parse_args()


def load_args(task_config):
    args = yaml.safe_load(open(f"{ROOT}/env_cfg/task_config/{task_config}.yml"))
    args.update(task_name="handover_block", task_config=task_config, ckpt_setting="intact", policy_name="INTACT")
    dt = args.setdefault("data_type", {}); dt.update(rgb=True, qpos=True, endpose=True)
    emb = yaml.safe_load(open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml")))
    cam = yaml.safe_load(open(CONFIGS_PATH + "_camera_config.yml"))
    args["head_camera_h"] = cam[args["camera"]["head_camera_type"]]["h"]
    args["head_camera_w"] = cam[args["camera"]["head_camera_type"]]["w"]
    e = args["embodiment"]; assert len(e) == 3
    args["left_robot_file"], args["right_robot_file"] = emb[e[0]]["file_path"], emb[e[1]]["file_path"]
    args["embodiment_dis"], args["dual_arm_embodied"] = e[2], False
    for side in ("left", "right"):
        args[f"{side}_embodiment_config"] = yaml.safe_load(open(os.path.join(args[f"{side}_robot_file"], "config.yml")))
    args.update(eval_mode=True, render_freq=0, eval_video_log=False)
    lim = yaml.safe_load(open(CONFIGS_PATH + "_eval_step_limit.yml"))
    return args, lim["handover_block"]


def prep(rgb):
    """Match the training pixels: legacy RoboTwin JPEG round trip (cv2, RGB passed as-is), then PIL bilinear 224."""
    ok, buf = cv2.imencode(".jpg", rgb)
    rgb = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return np.ascontiguousarray(np.asarray(Image.fromarray(rgb).resize((224, 224), Image.BILINEAR)), np.uint8)


def head(env):
    return env.get_obs()["observation"]["head_camera"]["rgb"].copy()


def move_block(env, rng):
    pose = env.box.get_pose(); p = np.array(pose.p)
    if p[2] > 0.86:
        return None
    for _ in range(100):
        x, y = rng.uniform(-0.25, -0.05), rng.uniform(0.0, 0.25)
        if np.hypot(x - p[0], y - p[1]) >= 0.08:
            break
    env.box.actor.set_pose(sapien.Pose([x, y, p[2]], pose.q))
    comp = env.box.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    comp.set_linear_velocity([0, 0, 0]); comp.set_angular_velocity([0, 0, 0])
    return dict(from_xy=p[:2].round(4).tolist(), to_xy=[round(x, 4), round(y, 4)], step=env.take_action_cnt)


args, step_lim = load_args(a.task_config)
import importlib
env = getattr(importlib.import_module("envs.handover_block"), "handover_block")()
conn = Client(a.sock, family="AF_UNIX", authkey=b"rt")
rng = np.random.default_rng(1234 + a.seed)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
vid_dir = os.path.splitext(os.path.abspath(a.out))[0] + "_videos"
import glob
pool = ([int(x) for x in open(a.seed_list).read().split()] if a.seed_list else
        sorted(int(os.path.basename(f)[4:-4]) for f in glob.glob(f"{a.seed_dir}/seed*.npz")))[: a.n]
pool = pool[a.shard::a.nshards]
print("seed pool", len(pool), pool[:5], flush=True)
rows = []
for seed in pool:
    z = np.load(f"{a.seed_dir}/seed{seed}.npz"); frames = list(z["frames"]); box0 = z["box0"].round(4).tolist()
    goals = [prep(f) for f in frames]
    try:
        env.setup_demo(now_ep_num=len(rows), seed=seed, is_test=True, **args)
    except Exception as e:
        raise RuntimeError(f"setup error for seed {seed}") from e
    env.step_lim = step_lim
    hist = np.zeros((5, 14), np.float32)
    record = len(rows) < a.videos; video = []; perturb = None; plans = 0; diag = []
    t0 = time.time(); err = None
    try:
        while not (env.eval_success or env.take_action_cnt >= env.step_lim):
            rgb = head(env); t = env.take_action_cnt
            g = goals[-1] if a.goal == "final" else goals[min(t + a.sub_offset, len(goals) - 1)]
            conn.send({"cmd": "act", "px": prep(rgb).tobytes(), "goal": g.tobytes(), "hist": hist.tobytes()})
            r = conn.recv(); plans += 1; diag.append(r["diag"])
            for act in np.frombuffer(r["act"], np.float32).reshape(-1, 14)[: a.exec_actions]:
                if a.perturb == "move" and perturb is None and env.take_action_cnt >= a.perturb_at:
                    perturb = move_block(env, rng) or {"skipped": "block already lifted", "step": env.take_action_cnt}
                env.take_action(act.astype(np.float64), action_type="qpos")
                hist = np.concatenate([hist[1:], act[None]], 0)
                if record:
                    # Keep the actual goal tensor fixed until the next replan.
                    video.append((head(env), g))
                if env.eval_success or env.take_action_cnt >= env.step_lim:
                    break
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    succ = bool(env.eval_success)
    final_box = np.array(env.box.get_pose().p).round(4).tolist()
    target = np.array(env.target_box.get_pose().p).round(4).tolist()
    env.close_env(clear_cache=(len(rows) % 5 == 4))
    rows.append(dict(seed=seed, success=succ, steps=int(env.take_action_cnt), expert_frames=len(frames), plans=plans,
                     box_start=box0, box_end=final_box, target=target, perturb=perturb, error=err,
                     seconds=round(time.time() - t0, 1),
                     mean_terminal_latent_error=float(np.mean([d.get("terminal_latent_error", np.nan) for d in diag])) if diag else None))
    print(json.dumps(rows[-1]), flush=True)
    if record and video:
        os.makedirs(vid_dir, exist_ok=True)
        h, w = video[0][0].shape[:2]
        vw = cv2.VideoWriter(f"{vid_dir}/seed{seed}_{'succ' if succ else 'fail'}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (w * 2, h))
        for f, seen_goal in video:
            gi = cv2.resize(seen_goal, (w, h))
            vw.write(np.concatenate([f, gi], 1)[..., ::-1])
        vw.release()
    json.dump(dict(goal=a.goal, perturb=a.perturb, n=len(rows), successes=sum(r["success"] for r in rows),
                   success_rate=100.0 * sum(r["success"] for r in rows) / len(rows), episodes=rows),
              open(a.out, "w"), indent=1)
conn.send({"cmd": "close"})
if len(rows) != len(pool) or any(row["error"] for row in rows):
    raise RuntimeError("Incomplete or errored shard. Inspect per-seed records before aggregation.")
print("DONE", a.goal, a.perturb, sum(r["success"] for r in rows), "/", len(rows))
