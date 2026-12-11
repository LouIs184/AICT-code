#!/usr/bin/env python3
"""Preflight diagnostic for the iterative-unrolling experiment (doc 23).

For every view in a list this script:

1. runs the frozen recovery U-Net to get ``x0 = B(s)``;
2. evaluates the coarse forward operator on ``x_gt`` and ``x0``;
3. computes ``g0 = grad_x 0.5*mean((F(x0)-y)**2)``;
4. reports whether ``-g0`` points toward ``x_gt`` (cosine) and whether a
   matched-norm physics step reduces the L1 error;
5. saves per-view CSV and a per-head summary JSON.

This is the P1 gate from ``Deepseek-docs/23``: if the cosine stays near zero
on the full valid set, the coarse-operator gradient carries little information
about the restoration error and the expensive unrolling runs are not justified.

Example::

    python scripts/diag_iterative.py \
      --config experiments/unet_varNF_residual.yaml \
      --checkpoint runs/UNet_varNF_Residual/checkpoints/model_at_epoch_040.dat \
      --list varNF_list/valid_varNF_views.txt \
      --out runs/iter_diag_valid
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.data import proj_reader
from src.models import (UNet2d, UNet2dDeepSuperviser, DenseUNet2d,
                        PhysConsistency)
from src.utils.io_utils import load_model

MODEL_MAP = {
    "UNet2d": UNet2d,
    "UNet2dDeepSuperviser": UNet2dDeepSuperviser,
    "DenseUNet2d": DenseUNet2d,
}


def _build_model(mc):
    cls = MODEL_MAP.get(mc.name)
    if cls is None:
        raise ValueError(f"unknown model: {mc.name}")
    return cls(in_chl=mc.in_chl, out_chl=mc.out_chl, model_chl=mc.model_chl,
               artifact_output=mc.artifact_output,
               residual_output=mc.residual_output,
               output_activation=mc.output_activation,
               residual_init=mc.residual_init)


def _forward(model, x, mc):
    out = model(x)
    if isinstance(out, (tuple, list)):
        out = out[0] if mc.artifact_output else out[-1]
    return out


def _rms(t):
    return t.flatten(1).pow(2).mean(1).sqrt()


def _head_from_path(path):
    p = path.replace("\\", "/")
    parts = p.split("/")
    for i, part in enumerate(parts):
        if part == "dose_1e8" and i >= 1:
            return parts[i - 1]
    # fall back to the usual .../<head>/dose_... pattern
    import re
    m = re.search(r"/(\d{2})/dose_", p)
    if m:
        return m.group(1)
    raise ValueError(f"cannot parse head id from {path}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True,
                    help="Recovery config (crop/clip/model settings)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--heads-json", default=None)
    ap.add_argument("--y-file", default="proj_pbi_fs_dec_blur.raw",
                    help="Observation file (4th image)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fracs", default="0.003,0.01,0.03,0.1",
                    help="Matched update sizes as a fraction of ||x0-x_gt||_2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc, mc = cfg.data, cfg.model
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    fracs = [float(v) for v in args.fracs.split(",") if v.strip()]
    if not fracs:
        sys.exit("--fracs is empty")

    heads_json = args.heads_json or dc.heads_json
    if not heads_json:
        sys.exit("--heads-json is required (per-head NF)")

    ds = proj_reader(
        paired_img_txt=args.list,
        norm_clip_max=float(dc.norm_clip_max),
        crop_rows=int(dc.crop_rows),
        crop_cols=int(dc.crop_cols),
        view_shape=tuple(dc.view_shape),
        phys_file=args.y_file,
        heads_json=heads_json,
        clip_meas=False,
    )
    if args.limit:
        ds.paired_files = ds.paired_files[: args.limit]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    model = _build_model(mc)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = load_model(model, ckpt).to(device).eval()

    phys = PhysConsistency(float(dc.norm_clip_max), int(cfg.physics.pad))
    phys = phys.to(device).eval()

    rows = []
    n_seen = 0
    for bi, batch in enumerate(loader):
        s = batch["ldct"].to(device, non_blocking=True)
        gt = batch["rdct"].to(device, non_blocking=True)
        y = batch["meas"].to(device, non_blocking=True)
        nf = batch["nf"].to(device, non_blocking=True).reshape(-1)

        with torch.no_grad():
            x0 = _forward(model, s, mc)

        xg = x0.detach().clone().requires_grad_(True)
        f0 = phys(xg, nf)
        d = 0.5 * (f0 - y).pow(2).flatten(1).mean(1)
        g, = torch.autograd.grad(d.sum(), xg)
        g = g.detach()

        with torch.no_grad():
            fgt = phys(gt, nf)
            rho_gt = _rms(fgt - y) / _rms(y - gt).clamp_min(1e-8)
            rho0 = _rms(f0.detach() - y) / _rms(y - x0).clamp_min(1e-8)
            err = gt - x0
            err_l2 = err.flatten(1).norm(dim=1)
            g_l2 = g.flatten(1).norm(dim=1)
            cos = ((-g) * err).flatten(1).sum(1) / (
                g_l2 * err_l2).clamp_min(1e-12)
            l1_before = (x0 - gt).abs().flatten(1).mean(1)
            step_stats = {}
            for frac in fracs:
                step = (frac * err_l2).view(-1, 1, 1, 1) * g / (
                    g_l2.view(-1, 1, 1, 1).clamp_min(1e-12))
                u = x0 - step
                ratio = (u - gt).flatten(1).norm(dim=1) / err_l2.clamp_min(1e-12)
                l1 = (u - gt).abs().flatten(1).mean(1)
                step_stats[frac] = (ratio, l1)

        for j in range(s.size(0)):
            if n_seen >= len(ds.paired_files):
                break
            line = ds.paired_files[n_seen].strip().split()
            path = line[0]
            head = _head_from_path(path)
            row = {
                "head": head,
                "view": int(line[2]) if len(line) > 2 else -1,
                "nf": float(nf[j].item()),
                "L1_before": float(l1_before[j].item()),
                "rho_gt": float(rho_gt[j].item()),
                "rho0": float(rho0[j].item()),
                "cos": float(cos[j].item()),
                "err_l2": float(err_l2[j].item()),
                "g_l2": float(g_l2[j].item()),
            }
            for frac, (ratio, l1) in step_stats.items():
                row[f"ratio_{frac}"] = float(ratio[j].item())
                row[f"L1_{frac}"] = float(l1[j].item())
            rows.append(row)
            n_seen += 1

        print(f"  {n_seen}/{len(ds)} views", end="\r", flush=True)

    print()
    if not rows:
        sys.exit("no views evaluated")

    os.makedirs(args.out, exist_ok=True)
    keys = list(rows[0].keys())
    with open(os.path.join(args.out, "per_view.csv"), "w",
              encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")

    def _agg(sub):
        out = {
            "views": len(sub),
            "mean_L1_before": float(np.mean([r["L1_before"] for r in sub])),
            "mean_rho_gt": float(np.mean([r["rho_gt"] for r in sub])),
            "mean_rho0": float(np.mean([r["rho0"] for r in sub])),
            "mean_cos": float(np.mean([r["cos"] for r in sub])),
            "median_cos": float(np.median([r["cos"] for r in sub])),
            "frac_cos_pos": float(np.mean([r["cos"] > 0 for r in sub])),
            "mean_g_l2": float(np.mean([r["g_l2"] for r in sub])),
        }
        for frac in fracs:
            ratios = np.asarray([r[f"ratio_{frac}"] for r in sub])
            out[f"frac_{frac}"] = {
                "mean_error_ratio": float(ratios.mean()),
                "median_error_ratio": float(np.median(ratios)),
                "frac_improves": float(np.mean(ratios < 1.0)),
            }
        return out

    by_head = {}
    for head in sorted({r["head"] for r in rows}):
        by_head[head] = _agg([r for r in rows if r["head"] == head])
    summary = {
        "config": os.path.abspath(args.config),
        "checkpoint": os.path.abspath(args.checkpoint),
        "list": os.path.abspath(args.list),
        "y_file": args.y_file,
        "clip_max": float(dc.norm_clip_max),
        "crop_rows": int(dc.crop_rows),
        "crop_cols": int(dc.crop_cols),
        "view_shape": list(dc.view_shape),
        "pad": int(cfg.physics.pad),
        "fracs": fracs,
        "overall": _agg(rows),
        "by_head": by_head,
    }
    with open(os.path.join(args.out, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'head':>5} {'views':>6} {'L1':>9} {'rho_gt':>7} "
          f"{'rho0':>7} {'cos':>7} {'med_cos':>8} {'cos>0':>7}")
    for head, a in by_head.items():
        print(f"{head:>5} {a['views']:>6} {a['mean_L1_before']:>9.5f} "
              f"{a['mean_rho_gt']:>7.3f} {a['mean_rho0']:>7.3f} "
              f"{a['mean_cos']:>7.3f} {a['median_cos']:>8.3f} "
              f"{a['frac_cos_pos']:>7.2f}")
    o = summary["overall"]
    print(f"{'all':>5} {o['views']:>6} {o['mean_L1_before']:>9.5f} "
          f"{o['mean_rho_gt']:>7.3f} {o['mean_rho0']:>7.3f} "
          f"{o['mean_cos']:>7.3f} {o['median_cos']:>8.3f} "
          f"{o['frac_cos_pos']:>7.2f}")
    print("\nmatched physics steps:")
    for frac in fracs:
        s = summary["overall"][f"frac_{frac}"]
        print(f"  frac={frac:<6} mean_err_ratio={s['mean_error_ratio']:.4f} "
              f"median={s['median_error_ratio']:.4f} "
              f"frac_improves={s['frac_improves']:.3f}")
    print(f"\nCSV: {os.path.join(args.out, 'per_view.csv')}")
    print(f"JSON: {os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    main()
