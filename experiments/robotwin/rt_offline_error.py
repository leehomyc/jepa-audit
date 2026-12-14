"""Offline check: does the trained policy predict the expert's next joint targets on recorded demos?
Same inputs as rt_policy_server.py (ImageNet-normalized current and goal frames, previous 5 joint targets
standardized as one block, get_action(horizon=5) -> 25 joint targets). Every 10th step of each demo.
Baselines: hold (repeat the current joint state) and velocity (extrapolate the last step).
Usage: rt_offline_error.py <exports/handover> <handover_piper_50.h5> <n_train_episodes> <out.json>"""
import json, os, sys, tempfile
from pathlib import Path
import h5py, numpy as np, torch
sys.path.insert(0, os.path.join(os.environ["JEPA_WORK"], "sun/SADL_rt/src/model"))
import stable_worldmodel as swm, stable_pretraining as spt
from torchvision.transforms import v2 as T

export, h5, n_train, out = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]), sys.argv[4]
cache = Path(tempfile.mkdtemp(prefix="rtoff_")); (cache / "checkpoints").mkdir()
(cache / "checkpoints" / "model").symlink_to(export)
model = swm.wm.utils.load_pretrained("model/weights_epoch_1.pt", cache_dir=str(cache)).to("cuda").eval()
model.requires_grad_(False); model.interpolate_pos_encoding = True
if hasattr(model, "set_actor_warmstart"): model.set_actor_warmstart(True)
else: model.actor_warmstart = True
st = json.loads((export / "action_stats.json").read_text())
mean, std = np.asarray(st["mean"], np.float32), np.asarray(st["std"], np.float32)
tf = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(**spt.data.dataset_stats.ImageNet), T.Resize(224)])
img = lambda a: tf(np.ascontiguousarray(a))[None, None].cuda()
ARM = [i for i in range(14) if i not in (6, 13)]
f = h5py.File(h5, "r"); P, A = f["pixels"], f["action"][:].astype(np.float32); Q = f["proprio"][:].astype(np.float32)
rows = []
for e, (off, L) in enumerate(zip(f["ep_offset"][:], f["ep_len"][:])):
    for t in range(5, L - 1, 10):
        hist = np.zeros((5, 14), np.float32); k = min(t, 5); hist[5 - k:] = A[off + t - k: off + t]
        tgt = A[off + t: off + min(t + 25, L)]
        for goal_mode, gi in (("sub", min(t + 25, L - 1)), ("final", L - 1)):
            info = {"pixels": img(P[off + t]), "goal": img(P[off + gi]),
                    "action": torch.from_numpy(((hist - mean) / std).reshape(1, 1, 70)).cuda()}
            with torch.inference_mode():
                plan = model.get_action(info, horizon=5)[0, :5].float().cpu().numpy().reshape(25, 14) * std + mean
            n = len(tgt); q = Q[off + t]; v = Q[off + t] - Q[off + t - 1]
            preds = {"model": plan[:n], "hold": np.repeat(q[None], n, 0), "velocity": q[None] + v[None] * np.arange(1, n + 1)[:, None]}
            r = dict(episode=e, split="train" if e < n_train else "heldout", t=t, goal=goal_mode)
            for name, p in preds.items():
                r[name + "_arm5"] = float(np.abs(p[:5, ARM] - tgt[:5, ARM]).mean())
                r[name + "_arm25"] = float(np.abs(p[:, ARM] - tgt[:, ARM]).mean())
                r[name + "_grip25"] = float(np.abs(p[:, [6, 13]] - tgt[:, [6, 13]]).mean())
            rows.append(r)
summary = {}
for split in ("train", "heldout"):
    for g in ("sub", "final"):
        sel = [r for r in rows if r["split"] == split and r["goal"] == g]
        if not sel:
            continue
        summary[f"{split}_{g}"] = {k: round(float(np.mean([r[k] for r in sel])), 4) for k in sel[0] if k.endswith(("arm5", "arm25", "grip25"))} | {"n": len(sel)}
json.dump(dict(summary=summary, rows=rows), open(out, "w"), indent=1)
print(json.dumps(summary, indent=1))
