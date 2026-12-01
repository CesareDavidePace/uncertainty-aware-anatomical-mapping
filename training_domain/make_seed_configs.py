"""Generate the 3-seed configs of the LSTM MC-dropout model with the canonical
label order and the corrected bone-length prior.

Base: configs/amass_lstm_baseline_mc_dropout.yaml (paper run 4kjq0a0k).
Changes: label_order=canonical, seed, wandb_name/tags, gpus=[0].
Each run is launched with CUDA_VISIBLE_DEVICES=<physical gpu>, so gpus=[0]
always means "the single GPU this process can see".

Effective bone-length-prior weight: train_al.py builds loss_config from the
TOP-LEVEL key `lambda_bone_length_prior` (train_al.py, loss_config dict); the
nested `loss_config:` block of the yaml is never read. The script asserts the
top-level value is 3.0 (as in the paper run and the ablation) and also writes
3.0 in the nested block so the file is not ambiguous.

Usage: python training_domain/make_seed_configs.py 42 43 44
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LAMBDA = 3.0
seeds = [int(s) for s in sys.argv[1:]] or [42, 43, 44]
base = yaml.safe_load(open(ROOT / "configs/amass_lstm_baseline_mc_dropout.yaml"))
assert float(base["lambda_bone_length_prior"]) == LAMBDA, base["lambda_bone_length_prior"]

for s in seeds:
    cfg = dict(base)
    cfg["seed"] = s
    cfg["label_order"] = "canonical"
    cfg["gpus"] = [0]
    cfg["lambda_bone_length_prior"] = LAMBDA
    if isinstance(cfg.get("loss_config"), dict):
        cfg["loss_config"] = dict(cfg["loss_config"], lambda_bone_length_prior=LAMBDA)
    cfg["wandb_name"] = f"seed{s}_canonical_prior_amass_lstm"
    cfg["wandb_tags"] = ["amass", "lstm", "mc_dropout", "canonical_order", "prior_fixed", f"seed{s}", "revision2_seeds"]
    out = ROOT / f"configs/amass_lstm_mc_dropout_canonical_s{s}.yaml"
    yaml.safe_dump(cfg, open(out, "w"), sort_keys=False)
    print(f"wrote {out.relative_to(ROOT)} | seed={cfg['seed']} | label_order={cfg['label_order']} "
          f"| lambda_bone_length_prior (effective, top-level)={cfg['lambda_bone_length_prior']} | wandb_name={cfg['wandb_name']}")
