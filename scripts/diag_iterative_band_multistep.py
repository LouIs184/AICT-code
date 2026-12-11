#!/usr/bin/env python3
"""2-3 step mid-band vs full-band updates (doc 23 §19).

The mid-band residual is the only band that consistently reduced edge RMSE
without worsening full-image L1 in the one-step band scan.  This script checks
whether that gain accumulates over 2-3 steps, using a **fixed absolute step**
(selected on valid) and the real measurement y.  No CNN, no GT in the update.

Example::

    python scripts/diag_iterative_band_multistep.py \
      --config experiments/unet_varNF_residual.yaml \
      --checkpoint runs/UNet_varNF_Residual/checkpoints/model_at_epoch_040.dat \
      --list varNF_list/valid_varNF_views.txt \
      --heads-json Options/varNF_heads.json \
      --out runs/iter_band3_valid --limit 1000
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diag_iterative_targets import PairDataset, _build_model, _forward, _edge_mask
from diag_iterative_gn import _make_jt
from diag_iterative_gn_multistep import _abs_metrics, _dval
from diag_iterative_bands import _band_masks, _filter_residual, _cos
from src.config import load_config
from src.models import FocalSpotMTF, MeasuredPhysics
from src.utils.io_utils import load_model


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--heads-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--y-file", default="proj_pbi_fs_dec_blur.raw")
    ap.add_argument("--mtf-h", default="./assets/mtf/mtf_h_mps.mat")
    ap.add_argument("--mtf-v", default="./assets/mtf/mtf_v_mps.mat")
    ap.add_argument("--focal-ratio", type=float, default=0.01)
    ap.add_argument("--pad", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--step", type=float, default=0.032)
    ap.add_argument("--bands", default="mid,full")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc, mc = cfg.data, cfg.model
    clip = float(dc.norm_clip_max)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    bands = [b.strip() for b in args.bands.split(",") if b.strip()]

    ds = PairDataset(args.list, args.y_file, clip, dc.crop_rows,
                     dc.crop_cols, tuple(dc.view_shape), args.heads_json)
    if args.limit:
        ds.rows = ds.rows[:args.limit]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    model = _build_model(mc)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = load_model(model, ckpt).to(device).eval()
    fs = FocalSpotMTF(args.mtf_h, args.mtf_v,
                      ratio=args.focal_ratio).to(device).double()
    obs = MeasuredPhysics(clip, args.pad, focal_spot=fs).to(device).eval()

    masks = None
    rows = []
    seen = 0
    for batch in loader:
        s = batch["s"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        nf = batch["nf"].to(device, non_blocking=True).reshape(-1)
        a = batch["pixel_size"].to(device, non_blocking=True).reshape(-1)
        mag = batch["mag"].to(device, non_blocking=True).reshape(-1)
        with torch.no_grad():
            x0 = _forward(model, s, mc)
        if masks is None:
            masks = _band_masks(gt.shape[-2], gt.shape[-1], device=device)
        mask = _edge_mask(gt)

        for j in range(x0.size(0)):
            if seen >= len(ds):
                break
            xj = x0[j:j + 1]
            gtj = gt[j:j + 1]
            yj = y[j:j + 1]
            nfj = nf[j:j + 1]
            aj = a[j:j + 1]
            magj = mag[j:j + 1]
            maskj = mask[j:j + 1]
            l1_0, rmse_0, edge_0 = _abs_metrics(xj, gtj, maskj)
            d0, _ = _dval(xj, yj, obs, nfj, aj, magj)

            for band in bands:
                x = xj
                for k in range(args.steps):
                    f, jt = _make_jt(obs, x, nfj, aj, magj)
                    r = (f.detach() - yj).detach()
                    rb = r if band == "full" else _filter_residual(r, masks[band])
                    g = jt(rb).detach()
                    gn = g.flatten().norm().clamp_min(1e-12)
                    cos = _cos(-g, x, gtj)
                    x = x - (args.step / gn) * g
                    l1, rmse, edge = _abs_metrics(x, gtj, maskj)
                    d_after, _ = _dval(x, yj, obs, nfj, aj, magj)
                    rows.append({
                        "band": band,
                        "step": k + 1,
                        "head": batch["head"][j]
                        if isinstance(batch["head"], list)
                        else batch["head"],
                        "view": int(batch["view"][j]),
                        "s": args.step,
                        "cos": cos,
                        "L1_init": l1_0,
                        "L1": l1,
                        "RMSE_init": rmse_0,
                        "RMSE": rmse,
                        "edge_init": edge_0,
                        "edge": edge,
                        "D_init": d0,
                        "D": d_after,
                    })
            seen += 1
        print(f"  {seen}/{len(ds)}", end="\r", flush=True)

    print()
    if not rows:
        sys.exit("no rows")
    os.makedirs(args.out, exist_ok=True)
    keys = list(rows[0].keys())
    with open(os.path.join(args.out, "per_view.csv"), "w",
              encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")

    summary = {"step": args.step, "by": {}}
    print(f"\nsteps={args.steps} fixed_step={args.step} bands={bands}")
    print(f"{'band':>5} {'step':>4} {'head':>5} {'n':>5} {'cos':>7} "
          f"{'L1_init':>10} {'L1':>10} {'dL1':>10} "
          f"{'edge_init':>10} {'edge':>10} {'dEdge':>10} "
          f"{'D_init':>8} {'D':>8}")
    for band in bands:
        for k in range(1, args.steps + 1):
            sub = [r for r in rows if r["band"] == band and r["step"] == k]
            for head in sorted({r["head"] for r in sub}) + ["all"]:
                ss = sub if head == "all" else [r for r in sub
                                                if r["head"] == head]
                if not ss:
                    continue
                d = {key: float(np.mean([r[key] for r in ss])) for key in
                     ("cos", "L1_init", "L1", "RMSE_init", "RMSE",
                      "edge_init", "edge", "D_init", "D")}
                d["n"] = len(ss)
                d["dL1"] = d["L1"] - d["L1_init"]
                d["dEdge"] = d["edge"] - d["edge_init"]
                d["frac_L1_better"] = float(np.mean(
                    [r["L1"] < r["L1_init"] for r in ss]))
                d["frac_edge_better"] = float(np.mean(
                    [r["edge"] < r["edge_init"] for r in ss]))
                summary["by"].setdefault(f"{band}|{k}", {})[head] = d
                print(f"{band:>5} {k:>4} {head:>5} {len(ss):>5} "
                      f"{d['cos']:>7.3f} {d['L1_init']:>10.6f} "
                      f"{d['L1']:>10.6f} {d['dL1']:>10.2e} "
                      f"{d['edge_init']:>10.6f} {d['edge']:>10.6f} "
                      f"{d['dEdge']:>10.2e} {d['D_init']:>8.4f} "
                      f"{d['D']:>8.4f}")

    with open(os.path.join(args.out, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nCSV: {os.path.join(args.out, 'per_view.csv')}")
    print(f"JSON: {os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    main()
