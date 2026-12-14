"""Convert RoboTwin 2.0 handover_block (piper, demo_clean) demos to the LeWM/stable-worldmodel HDF5
layout that Sun's INTACT+SADL trainer reads: per-row columns + ep_len/ep_offset.

pixels  : head_camera RGB (D435 320x240) resized to 224x224, uint8
action  : 14-d absolute joint target = joint_action/vector[t+1] (RoboTwin's own baseline convention),
          last frame holds position
proprio : 14-d current joint state joint_action/vector[t] (not used by the model, kept for diagnostics)
"""
import argparse, glob, io, os, re
import h5py, numpy as np
import cv2
from PIL import Image


def decode_rgb(buf):
    """RoboTwin/XPolicyLab convention (data/decode_image_bit.py): legacy buffers (no XPL-RGB1 marker) were written by
    cv2.imencode on an RGB array, so cv2.imdecode returns the original RGB; marked buffers are standard JPEG -> swap once."""
    b = bytes(buf)
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    return img[..., ::-1].copy() if b"XPL-RGB1" in b else img

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)          # .../piper_clean_50/data
p.add_argument("--out", required=True)
p.add_argument("--episodes", type=int, required=True)   # first N episodes (episode0..N-1)
p.add_argument("--camera", default="head_camera")
a = p.parse_args()

files = sorted(glob.glob(os.path.join(a.src, "episode*.hdf5")), key=lambda s: int(re.findall(r"(\d+)\.hdf5", s)[0]))
files = files[: a.episodes]
assert len(files) == a.episodes, len(files)
cols = {k: [] for k in ("pixels", "action", "proprio", "ep_idx", "step_idx")}
lens = []
for e, path in enumerate(files):
    with h5py.File(path, "r") as f:
        q = f["joint_action/vector"][:].astype(np.float32)
        jpgs = f[f"observation/{a.camera}/rgb"][:]
    T = len(q)
    imgs = np.stack([np.asarray(Image.fromarray(decode_rgb(j)).resize((224, 224), Image.BILINEAR)) for j in jpgs])
    act = np.concatenate([q[1:], q[-1:]], 0)
    cols["pixels"].append(imgs); cols["action"].append(act); cols["proprio"].append(q)
    cols["ep_idx"].append(np.full(T, e, np.int32)); cols["step_idx"].append(np.arange(T, dtype=np.int64))
    lens.append(T)
lens = np.asarray(lens, np.int32); offs = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
with h5py.File(a.out, "w") as g:
    for k, v in cols.items():
        v = np.concatenate(v, 0)
        chunks = (100,) + v.shape[1:] if k == "pixels" else None
        g.create_dataset(k, data=v, chunks=chunks)
    g.create_dataset("ep_len", data=lens); g.create_dataset("ep_offset", data=offs)
    g.attrs["source"] = "RoboTwin2.0 handover_block piper demo_clean; " + a.camera
print(a.out, "episodes", len(lens), "rows", int(lens.sum()), "len min/max", lens.min(), lens.max())
