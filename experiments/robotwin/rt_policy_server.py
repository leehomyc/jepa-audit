"""Serve Sun's exported INTACT model (Direct planner, zero search) to the RoboTwin sim over a Unix socket.
Reproduces his LeWM deployment path: ImageNet-normalized current frame + goal frame (history_len 1), previous
5 primitive actions standardized with the training stats as one 70-d block, model.get_action(horizon=5),
keep receding_horizon=5 blocks -> 25 primitive actions, de-standardize.
Usage: rt_policy_server.py <exports/handover dir> <socket path>"""
import json, os, sys, tempfile
from multiprocessing.connection import Listener
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, os.path.join(os.environ["JEPA_WORK"], "sun/SADL_rt/src/model"))
import stable_worldmodel as swm, stable_pretraining as spt
from torchvision.transforms import v2 as T

export, sock = Path(sys.argv[1]).resolve(), sys.argv[2]
cache = Path(tempfile.mkdtemp(prefix="rtpol_")); (cache / "checkpoints").mkdir()
(cache / "checkpoints" / "model").symlink_to(export)
model = swm.wm.utils.load_pretrained("model/weights_epoch_1.pt", cache_dir=str(cache)).to("cuda").eval()
model.requires_grad_(False); model.interpolate_pos_encoding = True
if hasattr(model, "set_actor_warmstart"): model.set_actor_warmstart(True)
else: model.actor_warmstart = True
st = json.loads((export / "action_stats.json").read_text())
mean, std = np.asarray(st["mean"], np.float32), np.asarray(st["std"], np.float32)
D = mean.size; H, BLOCK = 5, 5
tf = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(**spt.data.dataset_stats.ImageNet), T.Resize(224)])
img = lambda b: tf(np.frombuffer(b, np.uint8).reshape(224, 224, 3).copy())[None, None].cuda()
print("policy ready", export, "action_dim", model.get_action_dim(), "primitive", D, flush=True)
if os.path.exists(sock): os.remove(sock)
with Listener(sock, family="AF_UNIX", authkey=b"rt") as L:
    while True:
        conn = L.accept()
        try:
            while True:
                m = conn.recv()
                if m["cmd"] == "close": break
                hist = np.frombuffer(m["hist"], np.float32).reshape(BLOCK, D)
                info = {"pixels": img(m["px"]), "goal": img(m["goal"]),
                        "action": torch.from_numpy(((hist - mean) / std).reshape(1, 1, BLOCK * D)).cuda()}
                with torch.inference_mode():
                    a = model.get_action(info, horizon=H)
                plan = a[0, :H].float().cpu().numpy().reshape(H * BLOCK, D) * std + mean
                conn.send({"act": plan.astype(np.float32).tobytes(),
                           "diag": {k: float(v) for k, v in getattr(model, "last_direct_diagnostics", {}).items()}})
        except EOFError:
            pass
        finally:
            conn.close()
