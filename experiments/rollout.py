"""Log individual outcomes without changing the upstream policy or rollout loop."""

import os
import hashlib
import json
import sys
import time
from pathlib import Path
import eval_mujoco as ev
import torch
import h5py

WRONG = os.environ.get("SWAP_INSTRUCTION") == "1"
modes = ["visual_intact", "frame_align", "platonic_intact"]


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def data_index(suite, n):
    b = ev.benchmark.get_benchmark_dict()[suite]()
    files = ev.discover_libero_hdf5s()[suite]
    rows = []
    for tid in range(b.get_num_tasks()):
        task = b.get_task(tid)
        with h5py.File(ev.match_hdf5_for_task(task, files), "r") as f:
            for i in range(20, 20 + n):
                st = f[f"data/demo_{i}/states"][0]
                rows.append(
                    dict(
                        suite=suite,
                        task_id=tid,
                        language=task.language,
                        demo=i,
                        state=digest(st),
                    )
                )
    return rows


def instrument(suite, n, dest):
    refs = data_index(suite, n)
    counters = {m: 0 for m in modes}
    run = ev.run_closed_loop_episode

    def logged(**kw):
        mode = kw["mode"]
        row = refs[counters[mode]]
        assert row["state"] == digest(kw["init_state"])
        start = time.monotonic()
        result = run(**kw)
        if WRONG:
            expected = refs[((row["task_id"] + 5) % 10) * n]
            row["supplied_instruction"] = expected["language"].strip()
            assert row["supplied_instruction"] != row["language"].strip()
        info = dict(
            row,
            mode=mode,
            success=bool(result["success"]),
            steps=result["steps"],
            latency_ms=result["mean_latency_ms"],
            seconds=time.monotonic() - start,
        )
        with dest.open("a") as f:
            print(json.dumps(info, allow_nan=False), file=f, flush=True)
        counters[mode] += 1
        return result

    ev.run_closed_loop_episode = logged
    return counters


if __name__ == "__main__":

    def arg(opt):
        return sys.argv[sys.argv.index(opt) + 1]

    suite = arg("--suites")
    n = int(arg("--episodes-per-task"))
    out = Path(arg("--out-file"))
    dest = out.with_suffix(".jsonl")
    if dest.exists() or out.exists():
        raise FileExistsError(out)
    counts = instrument(suite, n, dest)
    # Each invocation uses a fixed set of 10 task prompts. Precompute one
    # at a time just as upstream does, then release the frozen network.
    OrigEmbedder = ev.SigLIPEmbedder

    class Cached:
        def __init__(self, device):
            base = OrigEmbedder(device=device)
            b = ev.benchmark.get_benchmark_dict()[suite]()
            self.cache = {}
            for i in range(b.get_num_tasks()):
                text = b.get_task(i).language.strip()
                supplied = b.get_task((i + 5) % 10).language.strip() if WRONG else text
                if WRONG:
                    assert supplied != text
                self.cache[text] = base.encode_texts([supplied])[0].cpu()
            del base
            torch.cuda.empty_cache()

        def encode_texts(self, texts):
            return torch.stack([self.cache[text] for text in texts])

    ev.SigLIPEmbedder = Cached
    with torch.no_grad():
        ev.main()
    expected = [0, 0, 10 * n] if os.environ.get("TANGENT_ONLY") == "1" else [10 * n] * 3
    assert list(counts.values()) == expected, counts
    print(
        "Episode counts",
        counts,
        "peak reserved MiB",
        torch.cuda.max_memory_reserved() / 2**20,
    )
