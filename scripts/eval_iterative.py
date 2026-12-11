#!/usr/bin/env python3
"""Evaluate a trained iterative-refinement CNN (doc 23).

Reports the frozen B baseline (``x0``) and the unrolled prediction on a cache
split (train / valid / zero_shot_19_20).  Optionally exports raw volumes in
physical units for visual inspection.

Example::

    python scripts/eval_iterative.py \
      --config experiments/iterative_varNF_onestep.yaml \
      --checkpoint runs/Iter_varNF_OneStep_Grad/checkpoints/best.dat \
      --split zero_shot_19_20 \
      --out runs/Iter_varNF_OneStep_Grad_eval_19_20
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pnp_common import build_denoiser
from src.config import load_iterative_config
from src.data.iterative_reader import IterativeReader
from src.losses import SSIM
from src.models import FocalSpotMTF, MeasuredPhysics, IterativeCNN, run_unroll


def _build_obs(cfg, device):
    oc = cfg.observation
    fs = None
    if oc.use_focal_spot:
        fs = FocalSpotMTF(oc.mtf_h, oc.mtf_v, ratio=oc.focal_ratio).to(device)
        fs = fs.double()
    return MeasuredPhysics(float(cfg.data.clip_max), int(oc.pad),
                           focal_spot=fs).to(device).eval()


def _log_nf_feat(nf, mean, std):
    z = (torch.log(nf.clamp_min(1e-6)) - mean) / max(std, 1e-8)
    return z.view(-1, 1, 1, 1)


def _edge_mask(gt):
    gx = torch.nn.functional.pad(gt[..., :, 1:] - gt[..., :, :-1], (0, 1))
    gy = torch.nn.functional.pad(gt[..., 1:, :] - gt[..., :-1, :],
                                 (0, 0, 0, 1))
    mag = (gx.pow(2) + gy.pow(2)).sqrt()
    q = torch.quantile(mag.flatten(1), 0.9, dim=1).view(-1, 1, 1, 1)
    return mag >= q


def _edge_rmse(pred, gt):
    m = _edge_mask(gt).to(pred.dtype)
    d = (pred - gt).pow(2)
    return (((d * m).flatten(1).sum(1) /
             m.flatten(1).sum(1).clamp_min(1)).sqrt())


def _list_for_split(cfg, split):
    if split == "train":
        return cfg.data.train_txt
    if split == "valid":
        return cfg.data.valid_txt
    return cfg.data.test_txt


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", choices=["train", "valid", "zero_shot_19_20"],
                    default="valid")
    ap.add_argument("--list", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save-raw", default=None)
    ap.add_argument("--steps", type=int, default=None,
                    help="Override unrolled steps from the checkpoint")
    ap.add_argument("--save-steps", default="",
                    help="Comma-separated step indices to export as "
                         "pred_step{k}.raw (e.g. 3,4,5,6)")
    ap.add_argument("--denoise-checkpoint", default=None,
                    help="Optional frozen denoiser applied after EVERY "
                         "unrolled step (Deepseek doc 26)")
    ap.add_argument("--denoise-sigma", type=float, default=5e-4,
                    help="Absolute denoiser strength in normalized units")
    args = ap.parse_args()

    cfg = load_iterative_config(args.config)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    # Checkpoint architecture overrides (the YAML may have been edited since).
    cfg.model.channels = int(ckpt.get("arch", {}).get(
        "channels", cfg.model.channels))
    cfg.model.in_chl = int(ckpt.get("arch", {}).get(
        "in_chl", cfg.model.in_chl))
    cfg.model.grad_mode = ckpt.get("grad_mode", cfg.model.grad_mode)
    cfg.unroll.steps = int(ckpt.get("steps", cfg.unroll.steps))
    if args.steps is not None:
        cfg.unroll.steps = int(args.steps)
    if "grad_band" in ckpt and str(ckpt["grad_band"]) != str(
            cfg.data.grad_band):
        raise ValueError(
            f"checkpoint grad_band={ckpt['grad_band']!r} != config "
            f"{cfg.data.grad_band!r}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    list_txt = args.list or _list_for_split(cfg, args.split)
    cache_dir = args.cache or os.path.join(cfg.data.cache_dir, args.split)
    ds = IterativeReader(
        list_txt, cache_dir, clip_max=cfg.data.clip_max,
        crop_rows=cfg.data.crop_rows, crop_cols=cfg.data.crop_cols,
        view_shape=tuple(cfg.data.view_shape), heads_json=cfg.data.heads_json,
        grad_band=cfg.data.grad_band)
    if args.limit:
        ds.rows = ds.rows[:args.limit]
        ds.n = len(ds.rows)
        ds.heads = ds.heads[:args.limit]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    cnn = IterativeCNN(in_chl=cfg.model.in_chl, channels=cfg.model.channels,
                       zero_init_last=cfg.model.zero_init_last).to(device)
    cnn.load_state_dict(ckpt["state_dict"])
    cnn.eval()
    obs = _build_obs(cfg, device)

    post_step = None
    denoise_sigma = None
    if args.denoise_checkpoint:
        den, den_ckpt = build_denoiser(args.denoise_checkpoint, device)
        denoise_sigma = float(args.denoise_sigma)
        if denoise_sigma <= 0:
            raise ValueError("--denoise-sigma must be > 0")
        print(f"per-step denoiser: {args.denoise_checkpoint} "
              f"(sigma {denoise_sigma:g}, "
              f"{denoise_sigma / float(den_ckpt['sigma_hat']):.2f}x sigma_hat)")

        def post_step(x):
            with torch.no_grad():
                sig = torch.full((x.size(0),), denoise_sigma,
                                 device=x.device, dtype=x.dtype)
                return den(x, sig).detach()
    grad_rms = float(ckpt.get("grad_rms", ds.grad_rms))
    nf_mean = float(ckpt.get("nf_log_mean", ds.nf_log_mean))
    nf_std = float(ckpt.get("nf_log_std", ds.nf_log_std))
    grad_mode = cfg.model.grad_mode
    steps = int(cfg.unroll.steps)
    save_steps = [int(v) for v in args.save_steps.split(",") if v.strip()]
    if any(k < 1 or k > steps for k in save_steps):
        raise ValueError(
            f"--save-steps {save_steps} must be within 1..{steps}")
    criterion = SSIM(data_range=1.0).to(device)

    print(f"checkpoint: {args.checkpoint}")
    print(f"steps={steps} grad_mode={grad_mode} grad_rms={grad_rms:.4e}")
    print(f"split={args.split} ({len(ds)} views)")

    rows = []
    by_head = {}
    step_stats = {}
    raw = None
    if args.save_raw:
        os.makedirs(args.save_raw, exist_ok=True)
        counts = {}
        for h in ds.heads:
            counts[h] = counts.get(h, 0) + 1
        hgt, wgt = ds.shape
        raw = {"counts": counts, "pos": {h: 0 for h in counts},
               "mm": {}}
        names = ["input", "gt", "x0", "pred"]
        names += [f"pred_step{k}" for k in save_steps if k != steps]
        for h, n in counts.items():
            d = os.path.join(args.save_raw, h, "dose_1e8")
            os.makedirs(d, exist_ok=True)
            for name in names:
                raw["mm"][(h, name)] = np.memmap(
                    os.path.join(d, f"{name}.raw"), dtype="<f4", mode="w+",
                    shape=(n, hgt, wgt))

    idx = 0
    for batch in loader:
        x0 = batch["x0"].to(device, non_blocking=True)
        s = batch["s"].to(device, non_blocking=True)
        g0 = batch["g0"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        nf = batch["nf"].to(device, non_blocking=True).reshape(-1)
        a = batch["pixel_size"].to(device, non_blocking=True).reshape(-1)
        mag = batch["mag"].to(device, non_blocking=True).reshape(-1)
        heads = batch["head"]
        if isinstance(heads, str):
            heads = [heads]
        lf = _log_nf_feat(nf, nf_mean, nf_std)

        if steps > 1:
            with torch.enable_grad():
                xs, gs = run_unroll(cnn, obs, x0, s, g0, nf, a, mag,
                                    batch["y"].to(device, non_blocking=True),
                                    lf, grad_rms, steps=steps,
                                    grad_mode=grad_mode,
                                    post_step=post_step)
            xs = [x.detach() for x in xs]
        else:
            with torch.no_grad():
                xs, gs = run_unroll(cnn, obs, x0, s, g0, nf, None, None,
                                    None, lf, grad_rms, steps=1,
                                    grad_mode=grad_mode,
                                    post_step=post_step)
        pred = xs[-1]

        for j in range(pred.size(0)):
            if idx >= len(ds.rows):
                break
            p_j = pred[j:j + 1]
            g_j = gt[j:j + 1]
            x_j = x0[j:j + 1]
            mse0 = (x_j - g_j).pow(2).mean().item()
            msep = (p_j - g_j).pow(2).mean().item()
            l1_0 = (x_j - g_j).abs().mean().item()
            l1_p = (p_j - g_j).abs().mean().item()
            psnr0 = -10.0 * math.log10(mse0 + 1e-8)
            psnrp = -10.0 * math.log10(msep + 1e-8)
            ssim0 = criterion(x_j, g_j).item()
            ssim_p = criterion(p_j, g_j).item()
            edge0 = _edge_rmse(x_j, g_j).item()
            edgep = _edge_rmse(p_j, g_j).item()
            h = heads[j]
            for k in range(1, steps + 1):
                pk = xs[k][j:j + 1]
                st = step_stats.setdefault((k, h), {
                    "views": 0, "l1": 0.0, "edge": 0.0})
                st["views"] += 1
                st["l1"] += (pk - g_j).abs().mean().item()
                st["edge"] += _edge_rmse(pk, g_j).item()
            r = {
                "head": h,
                "view": int(ds.rows[idx][2]),
                "nf": float(nf[j].item()),
                "l1_x0": l1_0,
                "l1_pred": l1_p,
                "psnr_x0": psnr0,
                "psnr_pred": psnrp,
                "ssim_x0": ssim0,
                "ssim_pred": ssim_p,
                "edge_x0": edge0,
                "edge_pred": edgep,
                "delta_l1": l1_p - l1_0,
                "delta_psnr": psnrp - psnr0,
                "delta_edge": edgep - edge0,
            }
            rows.append(r)
            st = by_head.setdefault(h, {"views": 0, "l1_x0": 0.0,
                                        "l1_pred": 0.0, "psnr_x0": 0.0,
                                        "psnr_pred": 0.0, "ssim_x0": 0.0,
                                        "ssim_pred": 0.0, "edge_x0": 0.0,
                                        "edge_pred": 0.0, "improve": 0,
                                        "edge_improve": 0})
            st["views"] += 1
            for k in ("l1_x0", "l1_pred", "psnr_x0", "psnr_pred",
                      "ssim_x0", "ssim_pred", "edge_x0", "edge_pred"):
                st[k] += r[k]
            st["improve"] += int(l1_p < l1_0)
            st["edge_improve"] += int(edgep < edge0)

            if raw is not None:
                pos = raw["pos"][h]
                scale = float(cfg.data.clip_max)
                for name, t in (("input", s[j:j + 1]), ("gt", g_j),
                                ("x0", x_j), ("pred", p_j)):
                    raw["mm"][(h, name)][pos] = (
                        t[0, 0] * scale).detach().cpu().numpy().astype("<f4")
                for k in save_steps:
                    if k == steps:
                        continue
                    t = xs[k][j:j + 1]
                    raw["mm"][(h, f"pred_step{k}")][pos] = (
                        t[0, 0] * scale).detach().cpu().numpy().astype("<f4")
                raw["pos"][h] = pos + 1
            idx += 1
        print(f"  {idx}/{len(ds)}", end="\r", flush=True)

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

    summary = {"checkpoint": os.path.abspath(args.checkpoint),
               "split": args.split, "steps": steps, "grad_mode": grad_mode,
               "denoise_checkpoint": (os.path.abspath(args.denoise_checkpoint)
                                      if args.denoise_checkpoint else None),
               "denoise_sigma": denoise_sigma,
               "views": len(rows), "by_head": {}}
    print(f"\n{'head':>5} {'views':>6} {'L1_x0':>9} {'L1_pred':>9} "
          f"{'PSNR_x0':>9} {'PSNR_p':>9} {'SSIM_x0':>8} {'SSIM_p':>8} "
          f"{'edge_x0':>9} {'edge_p':>9} {'improve':>8}")
    for h in sorted(by_head):
        s = by_head[h]
        n = s["views"]
        d = {k: s[k] / n for k in ("l1_x0", "l1_pred", "psnr_x0", "psnr_pred",
                                   "ssim_x0", "ssim_pred", "edge_x0",
                                   "edge_pred")}
        d["frac_improve"] = s["improve"] / n
        d["frac_edge_improve"] = s["edge_improve"] / n
        summary["by_head"][h] = d
        print(f"{h:>5} {n:>6} {d['l1_x0']:>9.6f} {d['l1_pred']:>9.6f} "
              f"{d['psnr_x0']:>9.3f} {d['psnr_pred']:>9.3f} "
              f"{d['ssim_x0']:>8.4f} {d['ssim_pred']:>8.4f} "
              f"{d['edge_x0']:>9.6f} {d['edge_pred']:>9.6f} "
              f"{d['frac_improve']:>8.3f}")
    n = len(rows)
    d = {k: float(np.mean([r[k] for r in rows])) for k in
         ("l1_x0", "l1_pred", "psnr_x0", "psnr_pred", "ssim_x0", "ssim_pred",
          "edge_x0", "edge_pred", "delta_l1", "delta_psnr", "delta_edge")}
    d["frac_improve"] = float(np.mean([r["l1_pred"] < r["l1_x0"] for r in rows]))
    d["frac_edge_improve"] = float(np.mean(
        [r["edge_pred"] < r["edge_x0"] for r in rows]))
    summary["overall"] = d
    print(f"{'all':>5} {n:>6} {d['l1_x0']:>9.6f} {d['l1_pred']:>9.6f} "
          f"{d['psnr_x0']:>9.3f} {d['psnr_pred']:>9.3f} "
          f"{d['ssim_x0']:>8.4f} {d['ssim_pred']:>8.4f} "
          f"{d['edge_x0']:>9.6f} {d['edge_pred']:>9.6f} "
          f"{d['frac_improve']:>8.3f}")
    print(f"\n{'step':>4} {'head':>5} {'views':>6} {'L1':>10} {'edge':>10}")
    summary["steps"] = {}
    for k in range(1, steps + 1):
        hs = sorted({h for (kk, h) in step_stats if kk == k})
        for head in hs + ["all"]:
            keys = [(k, h) for h in hs] if head == "all" else [(k, head)]
            vals = [step_stats[key] for key in keys if key in step_stats]
            if not vals:
                continue
            n = sum(v["views"] for v in vals)
            l1 = sum(v["l1"] for v in vals) / n
            edge = sum(v["edge"] for v in vals) / n
            summary["steps"].setdefault(str(k), {})[head] = {
                "views": n, "l1": l1, "edge": edge}
            print(f"{k:>4} {head:>5} {n:>6} {l1:>10.6f} {edge:>10.6f}")
    with open(os.path.join(args.out, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if raw is not None:
        for mm in raw["mm"].values():
            mm.flush()
        with open(os.path.join(args.save_raw, "meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"checkpoint": os.path.abspath(args.checkpoint),
                       "steps": steps, "grad_mode": grad_mode,
                       "denoise_checkpoint": (
                           os.path.abspath(args.denoise_checkpoint)
                           if args.denoise_checkpoint else None),
                       "denoise_sigma": denoise_sigma,
                       "views": raw["counts"], "shape": list(ds.shape),
                       "clip_max": float(cfg.data.clip_max),
                       "dtype": "float32", "byte_order": "little-endian",
                       "order": "row-major; physical units = normalized * clip_max",
                       "files": ["input", "gt", "x0", "pred"] + [
                           f"pred_step{k}" for k in save_steps
                           if k != steps]}, f, indent=2)
        print(f"raw: {args.save_raw}")


if __name__ == "__main__":
    main()
