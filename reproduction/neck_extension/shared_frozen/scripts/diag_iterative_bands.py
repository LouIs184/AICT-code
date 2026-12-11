#!/usr/bin/env python3
"""Frequency-band residual backpropagation diagnostic (doc 23 §19).

For the same views/x0/1x operator and the real measurement y, decompose the
propagation residual ``r = F(x0)-y`` into low / mid / high radial-frequency
bands (smooth logistic masks), backpropagate each band separately, and compare
the resulting absorption update with the full-band update.

Each band update is a fixed **absolute** step length along the normalized
gradient (no GT in the step rule).  Absorption L1, RMSE and edge RMSE are
recorded; the step can be selected on valid and then applied to 19/20.

Example::

    python scripts/diag_iterative_bands.py \
      --config experiments/unet_varNF_residual.yaml \
      --checkpoint runs/UNet_varNF_Residual/checkpoints/model_at_epoch_040.dat \
      --list /tmp/valid_mix_100.txt \
      --heads-json Options/varNF_heads.json \
      --out runs/iter_bands_valid --limit 100
"""
import argparse
import json
import math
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
from src.config import load_config
from src.models import FocalSpotMTF, MeasuredPhysics
from src.utils.io_utils import load_model


def _band_masks(h, w, f_lo=1.0 / 32.0, f_hi=1.0 / 8.0, tau=0.005,
                device="cuda"):
    fy = torch.fft.fftfreq(h, d=1.0, device=device)
    fx = torch.fft.fftfreq(w, d=1.0, device=device)
    rho = (fy[:, None].pow(2) + fx[None, :].pow(2)).sqrt()
    w_lo = torch.sigmoid((f_lo - rho) / tau)
    w_hi = torch.sigmoid((rho - f_hi) / tau)
    w_mid = (1.0 - w_lo - w_hi).clamp_min(0.0)
    return {
        "low": w_lo,
        "mid": w_mid,
        "high": w_hi,
        "full": torch.ones_like(rho),
    }


def _filter_residual(r, mask):
    # r: (B,1,H,W); mask: (H,W)
    f = torch.fft.fft2(r[:, 0])
    out = torch.fft.ifft2(f * mask[None]).real
    return out[:, None]


def _cos(direction, x, gt):
    e = gt - x
    return float((direction * e).sum() /
                 (direction.norm() * e.norm()).clamp_min(1e-12))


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
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--f-lo", type=float, default=1.0 / 32.0)
    ap.add_argument("--f-hi", type=float, default=1.0 / 8.0)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--steps", default="0.001,0.002,0.004,0.008,0.016,0.032")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc, mc = cfg.data, cfg.model
    clip = float(dc.norm_clip_max)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    step_grid = [float(v) for v in args.steps.split(",") if v.strip()]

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
            f0 = obs(x0, nf, a, mag)
        if masks is None:
            h, w = gt.shape[-2:]
            masks = _band_masks(h, w, args.f_lo, args.f_hi, args.tau, device)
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
            f0j = f0[j:j + 1].detach()
            r = (f0j - yj).detach()
            _, jt = _make_jt(obs, xj, nfj, aj, magj)
            l1_0, rmse_0, edge_0 = _abs_metrics(xj, gtj, maskj)
            d0, _ = _dval(xj, yj, obs, nfj, aj, magj)

            for band, m in masks.items():
                rb = r if band == "full" else _filter_residual(r, m)
                g = jt(rb).detach()
                gn = g.flatten().norm().clamp_min(1e-12)
                cos = _cos(-g, xj, gtj)
                for s in step_grid:
                    u = xj - (s / gn) * g
                    l1, rmse, edge = _abs_metrics(u, gtj, maskj)
                    d_after, _ = _dval(u, yj, obs, nfj, aj, magj)
                    rows.append({
                        "band": band,
                        "head": batch["head"][j]
                        if isinstance(batch["head"], list)
                        else batch["head"],
                        "view": int(batch["view"][j]),
                        "s": s,
                        "cos": cos,
                        "L1_init": l1_0,
                        "L1": l1,
                        "RMSE_init": rmse_0,
                        "RMSE": rmse,
                        "edge_init": edge_0,
                        "edge": edge,
                        "D_init": d0,
                        "D": d_after,
                        "g_norm": float(gn),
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

    summary = {"bands": ["low", "mid", "high", "full"], "by": {}}
    print(f"\nsteps={step_grid} f_lo={args.f_lo:.4f} f_hi={args.f_hi:.4f}")
    print(f"{'band':>5} {'s':>8} {'head':>5} {'n':>4} {'cos':>7} "
          f"{'L1_init':>9} {'L1':>9} {'dL1':>10} "
          f"{'edge_init':>10} {'edge':>10} {'dEdge':>10} "
          f"{'D_init':>8} {'D':>8}")
    for band in summary["bands"]:
        for s in step_grid:
            sub = [r for r in rows if r["band"] == band
                   and abs(r["s"] - s) < 1e-12]
            for head in sorted({r["head"] for r in sub}) + ["all"]:
                ss = sub if head == "all" else [r for r in sub
                                                if r["head"] == head]
                if not ss:
                    continue
                d = {k: float(np.mean([r[k] for r in ss])) for k in
                     ("cos", "L1_init", "L1", "RMSE_init", "RMSE",
                      "edge_init", "edge", "D_init", "D", "g_norm")}
                d["n"] = len(ss)
                d["dL1"] = d["L1"] - d["L1_init"]
                d["dEdge"] = d["edge"] - d["edge_init"]
                d["frac_L1_better"] = float(np.mean(
                    [r["L1"] < r["L1_init"] for r in ss]))
                d["frac_edge_better"] = float(np.mean(
                    [r["edge"] < r["edge_init"] for r in ss]))
                summary["by"].setdefault(f"{band}|{s}", {})[head] = d
                print(f"{band:>5} {s:>8.4f} {head:>5} {len(ss):>4} "
                      f"{d['cos']:>7.3f} {d['L1_init']:>9.6f} "
                      f"{d['L1']:>9.6f} {d['dL1']:>10.2e} "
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
