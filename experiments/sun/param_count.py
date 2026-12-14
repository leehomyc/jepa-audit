"""How big is INTACT on the handover task? Instantiates the SADL release's paper-config model
(config/train/intact_goal.yaml) with RoboTwin's 14-d joint actions in 5-step blocks (70-d) and counts parameters.

Run from $JEPA_WORK/sun/SADL_rt/src/model (SADL 45dc31a plus data/cotrain_handover.yaml, a copy of cotrain_tworoom.yaml).
Prints 21.12 M: encoder 5.5, predictor 10.79, action encoder 0.21, projector 0.79, pred_proj 0.79, intent actor 3.04.
The release's shared-core contract that we trained (train_mixed.py, protocol.COMMON) reports 9,081,526 parameters
in runs_rt/<cell>/effective_model.json."""

import os
import sys

import hydra
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

sys.path.insert(0, ".")
with initialize_config_dir(version_base=None, config_dir=os.path.abspath("config/train")):
    cfg = compose(config_name="intact_goal", overrides=["data=cotrain_handover"])
with open_dict(cfg):
    cfg.model.action_encoder.input_dim = 70
    cfg.model.intent_actor.action_dim = 70
m = hydra.utils.instantiate(cfg.model)
total = sum(p.numel() for p in m.parameters())
parts = {n: round(sum(p.numel() for p in c.parameters()) / 1e6, 2) for n, c in m.named_children()}
print("intact_goal, 70-d actions:", round(total / 1e6, 2), "M", parts)
