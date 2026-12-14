"""Independent CPU audit of unseen demos using the published checkpoint interface."""

import os
import sys
import time
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn.functional as F
import dataset as ds
import eval_offline as ev

D = Path(os.environ.get("AUDIT_OUT", "audit-results"))
D.mkdir(exist_ok=True, parents=True)
device = torch.device("cpu")
torch.set_num_threads(5)


def save(name, obj):
    dest = D / (name + ".json")
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(dest)


def load_episodes(p, indices):
    episodes, cat = [], []
    for suite, paths in ds.discover_libero_hdf5s().items():
        assert len(paths) == 10
        for tid, path in enumerate(paths):
            gid = len(cat)
            with h5py.File(path, "r") as f:
                data = f["data"]
                ins = json.loads(data.attrs["problem_info"])[
                    "language_instruction"
                ].strip()
                cat.append(
                    dict(
                        suite=suite,
                        instruction=ins,
                        local_task_id=tid,
                        global_task_id=gid,
                    )
                )
                for i in indices:
                    key = f"demo_{i}"
                    grp = data[key]
                    obs = grp["obs"]
                    av, wr = [
                        obs[k][:].transpose(0, 3, 1, 2).copy()
                        for k in ("agentview_rgb", "eye_in_hand_rgb")
                    ]
                    pr = (
                        ds.extract_proprio_from_hdf5_obs(obs) - p["proprio_mean"]
                    ) / p["proprio_std"]
                    episodes.append(
                        ds.EpisodeRecord(
                            suite,
                            tid,
                            gid,
                            path,
                            key,
                            ins,
                            av,
                            wr,
                            pr,
                            grp["actions"][:].astype("float32"),
                        )
                    )
    assert len(episodes) == 40 * len(indices)
    return dict(val_episodes=episodes, train_episodes=[], task_catalog=cat)


def provenance():
    # Mirror the public motion filtering, ordering and linear subsampling, without loading pixels.
    from types import SimpleNamespace

    train = []
    val = []
    checks = {}
    for s, files in ds.discover_libero_hdf5s().items():
        same_st = same_act = 0
        for path in files:
            with h5py.File(path, "r") as f:
                d = f["data"]
                ins = json.loads(d.attrs["problem_info"])[
                    "language_instruction"
                ].strip()
                states = set()
                acts = set()
                for i in range(34):
                    g = d["demo_" + str(i)]
                    ac = g["actions"][:]
                    st = g["states"][0].tobytes()
                    if i < 20:
                        states.add(st)
                        acts.add(ac.tobytes())
                    else:
                        same_st += int(st in states)
                        same_act += int(ac.tobytes() in acts)
                    if i < 24:
                        (train if i < 20 else val).append(
                            SimpleNamespace(
                                actions=ac.astype("float32"),
                                instruction=ins,
                                suite=s,
                                id=i,
                            )
                        )
        checks[s] = dict(
            n_files=len(files), same_initial_states=same_st, same_action_arrays=same_act
        )
    prov = {}
    for spec in ev.COUNTERFACTUAL_SPECS:
        candidates = []
        for ep in val + train[:120]:
            if spec["key"] == "left_right":
                if ep.suite != "libero_goal":
                    continue
            elif spec["task_substr"] not in ep.instruction:
                continue
            for t in range(3, len(ep.actions) - 6, 3):
                v = ep.actions[t : t + 5, :3].mean(axis=0)
                mf = spec["motion_filter"]
                if (
                    np.linalg.norm(v) < 0.12
                    or (mf == "lift" and v[2] < 0.12)
                    or (mf == "insert" and v[2] > -0.08)
                    or (mf == "lateral" and abs(v[1]) < 0.12)
                ):
                    continue
                candidates.append((ep.instruction, ep.id, t))
        chosen = [
            candidates[j]
            for j in np.linspace(
                0, len(candidates) - 1, num=min(30, len(candidates)), dtype=int
            )
        ]
        prov[spec["key"]] = dict(
            n=len(chosen),
            from_train=sum(i < 20 for _, i, _ in chosen),
            unique_episodes=len(set((ins, i) for ins, i, _ in chosen)),
            selected=chosen,
        )
    save("split_audit", dict(reversal=prov, overlap_with_train_demos_20_to_33=checks))
    print(
        "training windows in public reversal",
        {k: v["from_train"] for k, v in prov.items()},
        flush=True,
    )


@torch.no_grad()
def matched(net, mode, corpus, embed):
    # Same image, proprioception and action history, all ten prompts.
    rows = []
    for s in ds.SUITES:
        prompts = [r["instruction"] for r in corpus["task_catalog"] if r["suite"] == s]
        assert len(set(prompts)) == 10
        E = embed.encode_texts(prompts)
        for ep in corpus["val_episodes"]:
            if ep.suite != s:
                continue
            tid = ep.task_id
            assert ep.instruction == prompts[tid]
            idx = np.linspace(5, len(ep.actions) - 12, 6, dtype=int)
            offsets = np.arange(5)
            t = np.r_[idx, idx + 5, np.minimum(idx + 25, len(ep.actions) - 1)]
            z = net.encode_single(
                *(
                    torch.from_numpy(arr[t])
                    for arr in (ep.agentview, ep.wrist, ep.proprio)
                )
            )[1]
            z0, z1, zgoal = z.chunk(3)
            prev = torch.from_numpy(ep.actions[idx[:, None] + offsets - 5])
            y = torch.from_numpy(ep.actions[idx[:, None] + offsets])

            def error(a):
                return (a[..., :6] - y[..., :6]).abs().mean(dim=(-2, -1))

            def predict(z, m, pa):
                emb = net.action_encoder(pa.reshape(len(z), 1, 35))[:, 0]
                return (
                    net.intent_actor.action_mean(z, m, emb).view(-1, 5, 7).clamp(-1, 1)
                )

            base = dict(
                suite=s,
                task=tid,
                instruction=ep.instruction,
                demo=ep.demo_key,
                repeat_mae=error(prev).mean().item(),
                zero_action_mae=error(torch.zeros_like(y)).mean().item(),
            )
            if mode == "visual_intact":
                m = (zgoal - z0) / 5
                a = predict(z0, m, prev)
                base["mae"] = error(a).mean().item()
                base["cos25"] = F.cosine_similarity(m, z1 - z0).mean().item()
            else:
                zz = z0.repeat(10, 1)
                ee = E.repeat_interleave(len(z0), 0)
                if mode == "platonic_intact":
                    mm = net.tangent_head(zz, ee, detach_state=True)[0]
                else:
                    mm = net.frame_head.endpoint_intent(zz, ee)[0] / 5
                aa = predict(zz, mm, prev.repeat(10, 1, 1)).view(10, 6, 5, 7)
                err = error(aa).mean(1)
                other = torch.arange(10) != tid
                a = aa[tid]
                m = mm.view(10, 6, -1)[tid]
                cos = F.cosine_similarity(mm.view(10, 6, -1), z1 - z0, dim=-1).mean(1)
                base.update(
                    mae=err[tid].item(),
                    wrong_mae=err[other].mean().item(),
                    wrong_minus_correct=(err[other].mean() - err[tid]).item(),
                    best_instruction=float(err.argmin().item() == tid),
                    cos=cos[tid].item(),
                    wrong_cos=cos[other].mean().item(),
                    mean_change=(aa[other, :, :, :6] - a[:, :, :6]).abs().mean().item(),
                    candidate_maes=err.tolist(),
                )
            # Verify the independent path against the original forward function.
            if ep.demo_key == "demo_30":
                args = (
                    {"z_goal": zgoal}
                    if mode == "visual_intact"
                    else {"e_siglip": E[tid : tid + 1].expand(6, -1)}
                )
                a2, _, _ = net.act_direct(
                    *(
                        torch.from_numpy(arr[idx])
                        for arr in (ep.agentview, ep.wrist, ep.proprio)
                    ),
                    prev.reshape(6, -1),
                    mode=mode,
                    **args,
                )
                torch.testing.assert_close(a, a2, atol=3e-5, rtol=3e-4)
            base["no_intent_mae"] = (
                error(predict(z0, torch.zeros_like(m), prev)).mean().item()
            )
            base["no_history_mae"] = (
                error(predict(z0, m, torch.zeros_like(prev))).mean().item()
            )
            rows.append(base)
    assert len(rows) == 160

    def agg(sub):
        return {
            k: float(np.mean([r[k] for r in sub]))
            for k in sub[0]
            if isinstance(sub[0][k], float)
        }

    return dict(
        all=agg(rows),
        suites={s: agg([r for r in rows if r["suite"] == s]) for s in ds.SUITES},
        episodes=rows,
    )


@torch.no_grad()
def main():
    provenance()
    runs = Path(sys.argv[1])
    label = runs.name
    embed = ds.SigLIPEmbedder(device="cpu")
    corpus = None
    modes = (
        ["platonic_intact"]
        if os.environ.get("TANGENT_ONLY") == "1"
        else ["visual_intact", "frame_align", "platonic_intact"]
    )
    for mode in modes:
        checkpoint = runs / (mode + ".pt")
        dest = f"{label}_{mode}_controls"
        deadline = time.time() + 4200
        while not (runs / f"train_summary_{mode}.json").exists():
            if time.time() > deadline:
                raise TimeoutError(checkpoint)
            time.sleep(10)
        net, p = ev.load_trained_model(checkpoint, device)
        assert p["mode"] == mode and p["history"][-1]["step"] == 2200
        assert all(torch.isfinite(t).all() for t in p["model_state"].values())
        ckhash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        prev = D / (dest + ".json")
        if prev.exists() and json.loads(prev.read_text())["sha256"] == ckhash:
            continue
        print("loaded", mode, ckhash, flush=True)
        if corpus is None:
            corpus = load_episodes(p, range(30, 34))
            mu, sigma = p["proprio_mean"], p["proprio_std"]
        np.testing.assert_array_equal(mu, p["proprio_mean"])
        np.testing.assert_array_equal(sigma, p["proprio_std"])
        results = {
            "mode": mode,
            "sha256": ckhash,
            "training_validation": p["val_metrics"],
            "split": "demo_30 to demo_33 per task, outside train, validation and 10-episode rollout pool",
            "alignment": ev.eval_retrieval_and_alignment(
                net, mode, corpus, embed, device
            ),
        }
        if mode != "visual_intact":
            results["reversal"] = ev.eval_counterfactual_motor_reversal(
                net, mode, corpus, embed, device
            )
            results["adverbs"] = ev.eval_unseen_adverb_scaling(
                net, mode, corpus, embed, device
            )
        print("strict heldout", results, flush=True)
        results["matched"] = matched(net, mode, corpus, embed)
        save(dest, results)
        print("matched", mode, results["matched"]["all"], flush=True)
    print("CPU CONTROL CHECKS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
