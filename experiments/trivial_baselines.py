"""Is the reproduction's headline 'val_tangent_cos' (Δz alignment) above trivial predictors?
Same validation transitions as src/eval_offline.py (6 evenly spaced t per held-out episode, tau = 5).
  model         : the checkpoint's own m_pred (reproduces val_tangent_cos)
  B1 const      : mean Δz over training episodes (no image, no language)
  B2 per-instr  : mean Δz of the same instruction over training episodes (language lookup table, no image)
  B3 momentum   : previous displacement z_t - z_{t-5} (image history only, no language)
Also reports the effective rank of Z and the share of Δz variance on its top-2 principal directions.
Run from open_solved_jepa/ with src on PYTHONPATH: python /path/to/trivial_baselines.py runs out.json"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from cka_losses import effective_rank
from dataset import SigLIPEmbedder, load_four_suite_corpus
from eval_offline import load_trained_model

runs, out = Path(sys.argv[1]), Path(sys.argv[2])
dev = torch.device("cuda")
siglip = SigLIPEmbedder(device="cuda")
corpus = load_four_suite_corpus(siglip=siglip, train_demos_per_task=20, val_demos_per_task=4)


def idx(L):
    t = np.linspace(5, max(6, L - 12), num=6, dtype=int)
    return t, np.clip(t + 5, 0, L - 1), np.clip(t - 5, 0, L - 1)


@torch.no_grad()
def enc(model, ep, ts):
    g = lambda a: torch.from_numpy(a[ts]).to(dev)
    return model.encode_single(g(ep.agentview), g(ep.wrist), g(ep.proprio))[1].float()


report = {}
for mode in ("visual_intact", "frame_align", "platonic_intact"):
    model, _ = load_trained_model(runs / f"{mode}.pt", dev)
    by_instr, all_tr = {}, []
    for ep in corpus["train_episodes"]:
        t0, t1, _ = idx(len(ep.actions))
        dz = (enc(model, ep, t1) - enc(model, ep, t0)).cpu()
        all_tr.append(dz); by_instr.setdefault(ep.instruction, []).append(dz)
    mean_all = torch.cat(all_tr).mean(0)
    mean_ins = {k: torch.cat(v).mean(0) for k, v in by_instr.items()}
    cos = {k: [] for k in ("model", "B1_const_mean_dz", "B2_per_instruction_mean_dz", "B3_momentum")}
    Z, DZ = [], []
    for ep in corpus["val_episodes"]:
        t0, t1, tm = idx(len(ep.actions))
        z0, z1, zm = enc(model, ep, t0), enc(model, ep, t1), enc(model, ep, tm)
        dz = z1 - z0
        e = siglip.encode_texts([ep.instruction]).to(dev).expand(len(t0), -1)
        with torch.no_grad():
            if mode == "platonic_intact":
                m, _ = model.tangent_head(z0, e, detach_state=True)
            elif mode == "frame_align":
                m, _ = model.frame_head.endpoint_intent(z0, e); m = m / 5.0
            else:
                gl = lambda a: torch.from_numpy(a[-1:]).to(dev).expand(len(t0), *a.shape[1:])
                zg = model.encode_single(gl(ep.agentview), gl(ep.wrist), gl(ep.proprio))[1].float()
                m = (zg - z0) / 5.0
        v = dz.norm(dim=-1) > 1e-4
        preds = dict(model=m.float(), B1_const_mean_dz=mean_all.to(dev).expand_as(dz),
                     B2_per_instruction_mean_dz=mean_ins.get(ep.instruction, mean_all).to(dev).expand_as(dz),
                     B3_momentum=(z0 - zm))
        for k, p in preds.items():
            if v.any():
                cos[k].extend(F.cosine_similarity(p[v], dz[v], dim=-1).cpu().tolist())
        Z.append(z0.cpu()); DZ.append(dz.cpu())
    Z, DZ = torch.cat(Z), torch.cat(DZ)
    s = torch.linalg.svdvals(DZ - DZ.mean(0)) ** 2
    report[mode] = dict({k: float(np.mean(c)) for k, c in cos.items()},
                        n_transitions=len(cos["model"]), projector_eff_rank=effective_rank(Z),
                        dz_eff_rank=effective_rank(DZ), dz_top2_variance_share=float(s[:2].sum() / s.sum()))
    print(mode, json.dumps(report[mode]), flush=True)
fields = {"model": "model", "constant_mean": "B1_const_mean_dz",
          "instruction_mean": "B2_per_instruction_mean_dz", "momentum": "B3_momentum",
          "n_transitions": "n_transitions", "projector_effective_rank": "projector_eff_rank",
          "displacement_effective_rank": "dz_eff_rank", "displacement_top2_variance_share": "dz_top2_variance_share"}
modes = {name: {key: stats[source] for key, source in fields.items()} for name, stats in report.items()}
out.write_text(json.dumps({"modes": modes}, indent=2))
