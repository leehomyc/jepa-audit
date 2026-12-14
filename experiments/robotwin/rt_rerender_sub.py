"""Re-render subgoal clips recorded before the renderer fix. The old renderer showed expert frame i+offset at
recorded frame i; the model actually received frame (plan start)+offset, fixed for each 25-action plan.
Every plan ran its full 25 actions unless the episode ended, so plan start = 25 * (i // 25).
Usage: rt_rerender_sub.py <videos dir> <seed pool dir> [offset=25]"""
import glob, os, re, sys
import cv2, numpy as np
from PIL import Image
vdir, pool = sys.argv[1], sys.argv[2]; off = int(sys.argv[3]) if len(sys.argv) > 3 else 25


def prep(rgb):  # identical to rt_eval.prep
    ok, buf = cv2.imencode(".jpg", rgb)
    rgb = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return np.ascontiguousarray(np.asarray(Image.fromarray(rgb).resize((224, 224), Image.BILINEAR)), np.uint8)


for path in sorted(glob.glob(f"{vdir}/seed*.mp4")):
    if path.endswith("_fixed.mp4"):
        continue
    seed = int(re.search(r"seed(\d+)_", os.path.basename(path)).group(1))
    frames = list(np.load(f"{pool}/seed{seed}.npz")["frames"])
    cap = cv2.VideoCapture(path); out = None; i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w2 = f.shape[:2]; w = w2 // 2
        if out is None:
            out = cv2.VideoWriter(path[:-4] + "_fixed.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (w2, h))
        g = prep(frames[min(25 * (i // 25) + off, len(frames) - 1)])
        f[:, w:] = cv2.resize(g, (w, h))[..., ::-1]
        out.write(f); i += 1
    out.release(); print(os.path.basename(path), i, "frames re-rendered", flush=True)
