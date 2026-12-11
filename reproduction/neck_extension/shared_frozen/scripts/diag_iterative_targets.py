#!/usr/bin/env python3
"""Paired target / crop-boundary diagnostic for the iterative scheme (doc 23).

For the **same views and the same x0 = B(s)**, this script computes the
coarse-operator gradient with two targets:

* ``real``  : y = proj_pbi_fs_dec_blur.raw (current data term);
* ``synth`` : F(x_gt), i.e. the same operator applied to the GT absorption.
  This removes the ``F(gt)-y`` term but is only a diagnostic (GT is used).

It compares the cosine with ``gt-x0``, matched-step absorption L1/RMSE and
edge-region RMSE.  A second pass embeds the crop prediction into the full
500x500 grid and compares:

* ``full_s``  : outside the crop filled with the SMO input s (realistic);
* ``full_gt`` : outside the crop filled with GT (oracle upper bound);
* ``full_zero``: outside zero.

The full-image operator still uses 1x propagation; the difference from the
crop run isolates the crop-boundary contribution (not the resolution).

Example::

    python scripts/diag_iterative_targets.py \
      --config experiments/unet_varNF_residual.yaml \
      --checkpoint runs/UNet_varNF_Residual/checkpoints/model_at_epoch_040.dat \
      --list varNF_list/valid_varNF_views.txt \
      --heads-json Options/varNF_heads.json \
      --out runs/iter_targets_valid
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.data.correction_reader import read_view_list, head_from_path
from src.data.proj_reader import (read_raw_view, crop_projection, nf_from_az)
from src.models import (UNet2d, UNet2dDeepSuperviser, DenseUNet2d,
                        FocalSpotMTF, MeasuredPhysics)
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


class PairDataset(Dataset):
    """Reads full 500x500 and cropped views for the same list line."""

    def __init__(self, list_txt, y_file, clip_max, crop_rows, crop_cols,
                 view_shape, heads_json):
        self.rows = read_view_list(list_txt)
        self.y_file = y_file
        self.clip = float(clip_max)
        self.crop_rows = int(crop_rows)
        self.crop_cols = int(crop_cols)
        self.view_shape = tuple(int(v) for v in view_shape)
        self.head_nf = {}
        self.head_az = {}
        with open(heads_json, encoding="utf-8") as f:
            tab = json.load(f)
        for h, az in tab.items():
            k = str(h).zfill(2)
            self.head_nf[k] = nf_from_az(az[0], az[1])
            self.head_az[k] = (float(az[0]), float(az[1]))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        input_path, label_path, view_idx = self.rows[i]
        s = read_raw_view(input_path, view_idx, self.view_shape)
        gt = read_raw_view(label_path, view_idx, self.view_shape)
        y_path = os.path.join(os.path.dirname(input_path), self.y_file)
        y = read_raw_view(y_path, view_idx, self.view_shape)

        s = np.clip(s, 0, self.clip) / self.clip
        gt = np.clip(gt, 0, self.clip) / self.clip
        y = y / self.clip

        def c(a):
            return crop_projection(a, self.crop_rows, self.crop_cols)

        head = head_from_path(input_path)
        a, z = self.head_az[head]
        return {
            "s_full": torch.from_numpy(s.astype(np.float32))[None],
            "gt_full": torch.from_numpy(gt.astype(np.float32))[None],
            "y_full": torch.from_numpy(y.astype(np.float32))[None],
            "s": torch.from_numpy(c(s).astype(np.float32))[None],
            "gt": torch.from_numpy(c(gt).astype(np.float32))[None],
            "y": torch.from_numpy(c(y).astype(np.float32))[None],
            "nf": torch.tensor(self.head_nf[head], dtype=torch.float32),
            "head": head,
            "view": int(view_idx),
            "pixel_size": torch.tensor(a, dtype=torch.float32),
            "mag": torch.tensor(1.0 + z / 1e6, dtype=torch.float32),
        }


def _edge_mask(gt):
    """High-gradient pixels (top 10% within each view)."""
    gx = F.pad(gt[..., :, 1:] - gt[..., :, :-1], (0, 1))
    gy = F.pad(gt[..., 1:, :] - gt[..., :-1, :], (0, 0, 0, 1))
    mag = (gx.pow(2) + gy.pow(2)).sqrt()
    q = torch.quantile(mag.flatten(1), 0.9, dim=1).view(-1, 1, 1, 1)
    return mag >= q


def _metrics_step(g, x0, gt, mask, frac):
    err = gt - x0
    eb = err.flatten(1).norm(dim=1).clamp_min(1e-12)
    gn = g.flatten(1).norm(dim=1).clamp_min(1e-12)
    step = (frac * eb).view(-1, 1, 1, 1) * g / gn.view(-1, 1, 1, 1)
    u = x0 - step
    d0 = (x0 - gt).abs().flatten(1).mean(1)
    d1 = (u - gt).abs().flatten(1).mean(1)
    r0 = (x0 - gt).pow(2).flatten(1).mean(1).sqrt()
    r1 = (u - gt).pow(2).flatten(1).mean(1).sqrt()
    # per-view edge mask is (B,1,H,W); reduce only those pixels
    def edge_rmse(p):
        d = (p - gt).pow(2)
        m = mask.to(d.dtype)
        return (d * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1)
    e0 = edge_rmse(x0).sqrt()
    e1 = edge_rmse(u).sqrt()
    cos = ((-g) * err).flatten(1).sum(1) / (
        gn * eb).clamp_min(1e-12)
    return {
        "cos": cos,
        "l1_before": d0,
        "l1_step": d1,
        "rmse_before": r0,
        "rmse_step": r1,
        "edge_before": e0,
        "edge_step": e1,
        "frac_improve": (d1 < d0).float(),
    }


def _grad_for_target(x0, target, obs, nf, a, mag):
    x = x0.detach().clone().requires_grad_(True)
    f = obs(x, nf, a, mag)
    d = 0.5 * (f - target).pow(2).flatten(1).mean(1)
    g, = torch.autograd.grad(d.sum(), x, create_graph=False)
    return g.detach()


def _add_rows(rows, tag, mode, batch, g, x0, gt, mask, fracs):
    m = _metrics_step(g, x0, gt, mask, fracs[0])
    for j in range(x0.size(0)):
        base = {
            "target": tag,
            "mode": mode,
            "head": batch["head"][j] if isinstance(batch["head"], list)
            else batch["head"],
            "view": int(batch["view"][j]),
            "frac": fracs[0],
            "cos": float(m["cos"][j]),
            "l1_before": float(m["l1_before"][j]),
            "l1_step": float(m["l1_step"][j]),
            "rmse_before": float(m["rmse_before"][j]),
            "rmse_step": float(m["rmse_step"][j]),
            "edge_before": float(m["edge_before"][j]),
            "edge_step": float(m["edge_step"][j]),
            "g_norm": float(g[j].flatten().norm()),
        }
        for frac in fracs[1:]:
            mm = _metrics_step(g[j:j + 1], x0[j:j + 1], gt[j:j + 1],
                               mask[j:j + 1], frac)
            base[f"l1_step_{frac}"] = float(mm["l1_step"][0])
            base[f"rmse_step_{frac}"] = float(mm["rmse_step"][0])
            base[f"edge_step_{frac}"] = float(mm["edge_step"][0])
        rows.append(base)


def _summary(rows):
    out = {}
    for key in sorted({(r["target"], r["mode"]) for r in rows}):
        tag, mode = key
        sub = [r for r in rows if r["target"] == tag and r["mode"] == mode]
        heads = sorted({r["head"] for r in sub})
        for h in heads + ["all"]:
            ss = sub if h == "all" else [r for r in sub if r["head"] == h]
            if not ss:
                continue
            d = {
                "views": len(ss),
                "cos": float(np.mean([r["cos"] for r in ss])),
                "cos_pos": float(np.mean([r["cos"] > 0 for r in ss])),
                "l1_before": float(np.mean([r["l1_before"] for r in ss])),
                "l1_step": float(np.mean([r["l1_step"] for r in ss])),
                "rmse_before": float(np.mean([r["rmse_before"] for r in ss])),
                "rmse_step": float(np.mean([r["rmse_step"] for r in ss])),
                "edge_before": float(np.mean([r["edge_before"] for r in ss])),
                "edge_step": float(np.mean([r["edge_step"] for r in ss])),
                "frac_improve": float(np.mean([r["l1_step"] < r["l1_before"]
                                               for r in ss])),
            }
            out.setdefault(f"{tag}|{mode}", {})[h] = d
    return out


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
    ap.add_argument("--use-focal-spot", action="store_true", default=True)
    ap.add_argument("--no-focal-spot", dest="use_focal_spot",
                    action="store_false")
    ap.add_argument("--pad", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--full-limit", type=int, default=200,
                    help="Only the first N views get the 500x500 full modes")
    ap.add_argument("--full-modes", default="s,gt,zero")
    ap.add_argument("--fracs", default="0.01,0.03")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc, mc = cfg.data, cfg.model
    view_shape = tuple(int(v) for v in dc.view_shape)
    clip = float(dc.norm_clip_max)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    fracs = [float(v) for v in args.fracs.split(",") if v.strip()]
    full_modes = [m.strip() for m in args.full_modes.split(",") if m.strip()]

    ds = PairDataset(args.list, args.y_file, clip, dc.crop_rows,
                     dc.crop_cols, view_shape, args.heads_json)
    if args.limit:
        ds.rows = ds.rows[:args.limit]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    model = _build_model(mc)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = load_model(model, ckpt).to(device).eval()

    fs = None
    if args.use_focal_spot:
        fs = FocalSpotMTF(args.mtf_h, args.mtf_v,
                          ratio=args.focal_ratio).to(device).double()
    obs = MeasuredPhysics(clip, args.pad, focal_spot=fs).to(device).eval()

    crop_r, crop_c = int(dc.crop_rows), int(dc.crop_cols)
    rows = []
    n_seen = 0
    for batch in loader:
        s = batch["s"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        nf = batch["nf"].to(device, non_blocking=True).reshape(-1)
        a = batch["pixel_size"].to(device, non_blocking=True).reshape(-1)
        mag = batch["mag"].to(device, non_blocking=True).reshape(-1)
        with torch.no_grad():
            x0 = _forward(model, s, mc)
        mask = _edge_mask(gt)

        # 1) crop, real target y
        g_real = _grad_for_target(x0, y, obs, nf, a, mag)
        _add_rows(rows, "real", "crop", batch, g_real, x0, gt, mask, fracs)

        # 2) crop, synthetic target F(gt)
        with torch.no_grad():
            fgt = obs(gt, nf, a, mag)
        g_syn = _grad_for_target(x0, fgt, obs, nf, a, mag)
        _add_rows(rows, "synth", "crop", batch, g_syn, x0, gt, mask, fracs)

        # 3) full 500x500, real y; only first full_limit views
        if n_seen < args.full_limit:
            s_full = batch["s_full"].to(device, non_blocking=True)
            gt_full = batch["gt_full"].to(device, non_blocking=True)
            y_full = batch["y_full"].to(device, non_blocking=True)
            h0, w0 = crop_r, crop_c
            h1, w1 = h0 + gt.shape[-2], w0 + gt.shape[-1]
            for mode in full_modes:
                if mode == "s":
                    x_full = s_full.clone()
                elif mode == "gt":
                    x_full = gt_full.clone()
                elif mode == "zero":
                    x_full = torch.zeros_like(s_full)
                else:
                    raise ValueError(f"unknown full mode: {mode}")
                x_full[..., h0:h1, w0:w1] = x0
                g_full = _grad_for_target(x_full, y_full, obs, nf, a, mag)
                g_crop = g_full[..., h0:h1, w0:w1]
                _add_rows(rows, "real", f"full_{mode}", batch, g_crop,
                          x0, gt, mask, fracs)

        n_seen += s.size(0)
        print(f"  {n_seen}/{len(ds)}", end="\r", flush=True)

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
    summary = {
        "list": os.path.abspath(args.list),
        "checkpoint": os.path.abspath(args.checkpoint),
        "full_limit": int(args.full_limit),
        "fracs": fracs,
        "frac": fracs[0],
        "results": _summary(rows),
    }
    with open(os.path.join(args.out, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nfrac={fracs[0]}")
    print(f"{'target':>7} {'mode':>10} {'head':>5} {'views':>6} "
          f"{'cos':>7} {'L1_before':>10} {'L1_step':>10} "
          f"{'edge_before':>11} {'edge_step':>10} {'improve':>7}")
    for key in sorted(summary["results"]):
        for h, d in summary["results"][key].items():
            tag, mode = key.split("|")
            print(f"{tag:>7} {mode:>10} {h:>5} {d['views']:>6} "
                  f"{d['cos']:>7.3f} {d['l1_before']:>10.5f} "
                  f"{d['l1_step']:>10.5f} {d['edge_before']:>11.5f} "
                  f"{d['edge_step']:>10.5f} {d['frac_improve']:>7.3f}")
    print(f"\nCSV: {os.path.join(args.out, 'per_view.csv')}")
    print(f"JSON: {os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    main()
