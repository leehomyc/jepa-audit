"""Build an evaluation seed pool from the recorded dataset itself: for each episode, the seed it was recorded on
and its own head-camera frames as goal images (decoded as RoboTwin does). Separates "the policy fails" from
"goal images captured by today's expert look different from the recording".
Usage: rt_dataset_pool.py <piper_clean_50 dir> <first_episode> <n_episodes> <out_dir>"""
import os, sys
import cv2, h5py, numpy as np
src, first, n, out = os.path.abspath(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), os.path.abspath(sys.argv[4])
os.makedirs(out, exist_ok=True)
seeds = [int(s) for s in open(f"{src}/seed.txt").read().split()]


def decode_rgb(buf):
    b = bytes(buf)
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    return img[..., ::-1].copy() if b"XPL-RGB1" in b else img


for i in range(first, first + n):
    rgb = h5py.File(f"{src}/data/episode{i}.hdf5", "r")["observation/head_camera/rgb"]
    frames = np.stack([decode_rgb(x) for x in rgb])
    np.savez_compressed(f"{out}/seed{seeds[i]}.npz", frames=frames, box0=np.zeros(3), episode=i)
    print(i, seeds[i], frames.shape, flush=True)
