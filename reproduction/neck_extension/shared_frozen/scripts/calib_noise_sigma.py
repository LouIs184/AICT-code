#!/usr/bin/env python3
"""Calibrate the PnP denoiser noise strength (GPT doc 25 §2).

The denoiser is trained on ``x_GT + sigma*eps`` in the normalized domain, so
``sigma`` must be given in that same unit.  The first version fixes the scale
from the *B-group output* before any PnP run:

1. run the frozen B recovery U-Net on a fixed subset of the training views;
2. take the high-pass residual ``hp = (x0 - gt) - mean3x3(x0 - gt)``;
3. keep only the flattest pixels of the clean GT (lowest ``--flat-percentile``
   percent of |grad gt|, fixed per view), so tissue edges do not inflate the
   estimate;
4. report ``sigma_hat = 1.4826 * MAD(hp)`` (robust Gaussian scale).

The result is a *prior strength* for denoising, not a measurement of the
detector noise.

Example::

    python scripts/calib_noise_sigma.py \
      --config experiments/unet_varNF_residual.yaml \
      --checkpoint runs/UNet_varNF_Residual/checkpoints/model_at_epoch_040.dat \
      --list varNF_list/train_varNF_views.txt \
      --heads-json Options/varNF_heads.json \
      --out runs/Denoiser_varNF/sigma_calib.json --limit 200
"""
import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diag_iterative_targets import PairDataset
from pnp_common import (flat_mask, highpass, load_recovery,
                        recovery_forward)
from src.config import load_config
from src.data.correction_reader import head_from_path


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True,
                    help="B-group recovery YAML (data/model/observation)")
    ap.add_argument("--checkpoint", required=True,
                    help="B-group recovery checkpoint")
    ap.add_argument("--list", required=True)
    ap.add_argument("--heads-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--y-file", default="proj_pbi_fs_dec_blur.raw")
    ap.add_argument("--limit", type=int, default=200,
                    help="Use the first N views of the list")
    ap.add_argument("--per-head", type=int, default=0,
                    help="Take at most N views from each head (spanning all "
                         "training heads); overrides --limit when > 0")
    ap.add_argument("--flat-percentile", type=float, default=30.0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc, mc = cfg.data, cfg.model
    clip = float(dc.norm_clip_max)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ds = PairDataset(args.list, args.y_file, clip, dc.crop_rows,
                     dc.crop_cols, tuple(dc.view_shape), args.heads_json)
    if args.per_head and args.per_head > 0:
        kept, per = [], {}
        for r in ds.rows:
            h = head_from_path(r[1])
            if per.get(h, 0) < args.per_head:
                kept.append(r)
                per[h] = per.get(h, 0) + 1
        ds.rows = kept
    elif args.limit:
        ds.rows = ds.rows[:args.limit]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    model, _ = load_recovery(args.config, args.checkpoint, device)

    pooled = []
    by_head = {}
    seen = 0
    for batch in loader:
        s = batch["s"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        heads = batch["head"]
        if isinstance(heads, str):
            heads = [heads]
        x0 = recovery_forward(model, s, mc)

        hp = highpass(x0 - gt, 3)
        m = flat_mask(gt, args.flat_percentile)
        for j in range(x0.size(0)):
            v = hp[j][m[j]].detach().cpu()
            if v.numel() == 0:
                continue
            pooled.append(v)
            by_head.setdefault(heads[j], []).append(v)
        seen += x0.size(0)
        print(f"  {seen}/{len(ds)}", end="\r", flush=True)
    print()

    if not pooled:
        sys.exit("no flat pixels collected; check the list and masks")

    allv = torch.cat(pooled).double()
    med = allv.median()
    sigma_hat = float(1.4826 * (allv - med).abs().median())
    hp_rms = float(allv.pow(2).mean().sqrt())

    out = {
        "sigma_hat": sigma_hat,
        "hp_rms": hp_rms,
        "median": float(med),
        "units": "normalized absorption (physical / clip_max)",
        "method": ("1.4826*MAD of 3x3 high-pass (B(s)-gt) over the flattest "
                   "GT-gradient pixels"),
        "flat_percentile": float(args.flat_percentile),
        "highpass_kernel": 3,
        "clip_max": clip,
        "crop_rows": int(dc.crop_rows),
        "crop_cols": int(dc.crop_cols),
        "view_shape": list(dc.view_shape),
        "views": int(seen),
        "recovery_config": os.path.abspath(args.config),
        "recovery_checkpoint": os.path.abspath(args.checkpoint),
        "list": os.path.abspath(args.list),
        "heads": sorted(by_head),
        "by_head": {},
    }
    for h, vals in sorted(by_head.items()):
        v = torch.cat(vals).double()
        out["by_head"][h] = {
            "views": len(vals),
            "pixels": int(v.numel()),
            "sigma_hat": float(1.4826 * (v - v.median()).abs().median()),
            "hp_rms": float(v.pow(2).mean().sqrt()),
        }

    d = os.path.dirname(os.path.abspath(args.out))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"views {seen}, flat pixels {allv.numel()}")
    print(f"sigma_hat = {sigma_hat:.6e} (normalized); hp RMS = {hp_rms:.6e}")
    for h, v in out["by_head"].items():
        print(f"  head {h}: sigma_hat {v['sigma_hat']:.6e} "
              f"({v['views']} views)")
    print(f"written: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
