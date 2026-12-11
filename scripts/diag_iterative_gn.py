#!/usr/bin/env python3
"""Damped Gauss-Newton single step vs ordinary gradient (doc 23, §17).

For the same views, the same ``x0 = B(s)`` and the same 1x observation
operator, compare two *equal-length* update directions:

* ordinary gradient  ``-J^T r``;
* damped Gauss-Newton ``(J^T J + lambda I)^-1 (-J^T r)``.

Both use the same step length ``frac * ||gt - x0||_2``.  Targets:

* ``real``  : y = 4th image;
* ``synth`` : F(x_gt) from the same operator (diagnostic only).

The GN system is solved with conjugate gradients using JVP/VJP products, so
the Jacobian is never formed.  ``lambda`` is relative to an estimate of the
mean eigenvalue of ``J^T J`` (Hutchinson with a few random directions).

Example::

    python scripts/diag_iterative_gn.py \
      --config experiments/unet_varNF_residual.yaml \
      --checkpoint runs/UNet_varNF_Residual/checkpoints/model_at_epoch_040.dat \
      --list varNF_list/valid_varNF_views.txt \
      --heads-json Options/varNF_heads.json \
      --out runs/iter_gn_valid --limit 100
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diag_iterative_targets import PairDataset, _build_model, _forward, _edge_mask
from src.config import load_config
from src.models import FocalSpotMTF, MeasuredPhysics
from src.utils.io_utils import load_model


def _jvp(func, x, v):
    _, out = torch.autograd.functional.jvp(func, x, v, create_graph=False)
    return out


def _make_jt(obs, x, nf, a, mag):
    xg = x.detach().clone().requires_grad_(True)
    f = obs(xg, nf, a, mag)

    def jt(u):
        g, = torch.autograd.grad((f * u).sum(), xg, retain_graph=True)
        return g

    return f.detach(), jt


def _cg(b, matvec, iters):
    """Plain conjugate gradients.

    ``matvec`` must already include the damping, i.e.
    ``matvec(v) = J^T J v + lam * v``.  (Earlier versions added ``lam`` again
    inside the loop, solving ``(J^T J + 2 lam I)``.)
    """
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = (r * r).sum()
    rs0 = rs.clone()
    if float(rs0) <= 0:
        return x
    for _ in range(iters):
        ap = matvec(p)
        denom = (p * ap).sum()
        if float(denom) <= 0:
            break
        alpha = rs / denom
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = (r * r).sum()
        if float(rs_new) <= 1e-12 * float(rs0):
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x


def _direction_metrics(direction, x0, gt, mask, frac):
    err = gt - x0
    eb = err.flatten().norm().clamp_min(1e-12)
    dn = direction.flatten().norm().clamp_min(1e-12)
    u = x0 + (frac * eb) * direction / dn
    cos = (direction * err).sum() / (dn * eb).clamp_min(1e-12)
    l1_b = (x0 - gt).abs().mean()
    l1_a = (u - gt).abs().mean()
    m = mask.to(u.dtype)
    rmse_b = ((x0 - gt).pow(2) * m).sum() / m.sum().clamp_min(1)
    rmse_a = ((u - gt).pow(2) * m).sum() / m.sum().clamp_min(1)
    return {
        "cos": float(cos),
        "l1_before": float(l1_b),
        "l1_after": float(l1_a),
        "edge_before": float(rmse_b.sqrt()),
        "edge_after": float(rmse_a.sqrt()),
        "dir_norm": float(dn),
    }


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
    ap.add_argument("--targets", default="real,synth")
    ap.add_argument("--fracs", default="0.03")
    ap.add_argument("--dampings", default="0.001,0.01,0.1")
    ap.add_argument("--cg-iters", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc, mc = cfg.data, cfg.model
    clip = float(dc.norm_clip_max)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    fracs = [float(v) for v in args.fracs.split(",") if v.strip()]
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    dampings = [float(v) for v in args.dampings.split(",") if v.strip()]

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
            fgt = obs(gt, nf, a, mag)
        mask = _edge_mask(gt)

        for j in range(x0.size(0)):
            if seen >= len(ds):
                break
            xj = x0[j:j + 1]
            gtj = gt[j:j + 1]
            nfj = nf[j:j + 1]
            aj = a[j:j + 1]
            magj = mag[j:j + 1]
            maskj = mask[j:j + 1]
            f0, jt = _make_jt(obs, xj, nfj, aj, magj)
            f0 = f0.detach()
            yj = y[j:j + 1]

            def op(z):
                return obs(z, nfj, aj, magj)

            # Hutchinson estimate of mean eigenvalue of J^T J
            gen = torch.Generator(device=device)
            gen.manual_seed(args.seed + seen)
            scale = 0.0
            for _ in range(2):
                v = torch.randn(xj.shape, generator=gen, device=xj.device,
                                dtype=xj.dtype)
                vn = v.flatten().norm().clamp_min(1e-12)
                jv = _jvp(op, xj, v)
                scale += float(jv.flatten().pow(2).sum() / (vn * vn))
            scale = max(scale / 2.0, 1e-12)

            for tag in targets:
                target = yj if tag == "real" else fgt[j:j + 1].detach()
                r = (f0 - target).detach()
                g = jt(r).detach()
                # ordinary gradient update direction is -g
                for frac in fracs:
                    base = _direction_metrics(-g, xj, gtj, maskj, frac)
                    for damp in dampings:
                        lam = damp * scale
                        b = -g

                        def matvec(v):
                            return jt(_jvp(op, xj, v)) + lam * v

                        delta = _cg(b, matvec, args.cg_iters)
                        gm = _direction_metrics(delta, xj, gtj, maskj, frac)
                        rows.append({
                            "target": tag,
                            "head": batch["head"][j]
                            if isinstance(batch["head"], list)
                            else batch["head"],
                            "view": int(batch["view"][j]),
                            "frac": frac,
                            "damping": damp,
                            "lam_rel": damp,
                            "est_scale": scale,
                            "cos_plain": base["cos"],
                            "cos_gn": gm["cos"],
                            "l1_before": base["l1_before"],
                            "l1_plain": base["l1_after"],
                            "l1_gn": gm["l1_after"],
                            "edge_before": base["edge_before"],
                            "edge_plain": base["edge_after"],
                            "edge_gn": gm["edge_after"],
                            "g_norm": float(g.flatten().norm()),
                            "gn_norm_raw": gm["dir_norm"],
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

    summary = {"list": os.path.abspath(args.list), "by": {}}
    print(f"\nfrac(s)={fracs} cg_iters={args.cg_iters}")
    print(f"{'target':>7} {'damp':>7} {'head':>5} {'n':>4} "
          f"{'cosP':>7} {'cosGN':>7} {'L1_before':>10} {'L1_plain':>10} "
          f"{'L1_GN':>10} {'edge_before':>11} {'edge_plain':>11} {'edge_GN':>10}")
    for tag in targets:
        for damp in dampings:
            sub = [r for r in rows if r["target"] == tag
                   and abs(r["damping"] - damp) < 1e-12]
            for head in sorted({r["head"] for r in sub}) + ["all"]:
                ss = sub if head == "all" else [r for r in sub
                                                if r["head"] == head]
                if not ss:
                    continue
                d = {k: float(np.mean([r[k] for r in ss])) for k in
                     ("cos_plain", "cos_gn", "l1_before", "l1_plain",
                      "l1_gn", "edge_before", "edge_plain", "edge_gn",
                      "g_norm", "gn_norm_raw")}
                d["n"] = len(ss)
                summary["by"].setdefault(f"{tag}|{damp}", {})[head] = d
                print(f"{tag:>7} {damp:>7.3g} {head:>5} {len(ss):>4} "
                      f"{d['cos_plain']:>7.3f} {d['cos_gn']:>7.3f} "
                      f"{d['l1_before']:>10.5f} {d['l1_plain']:>10.5f} "
                      f"{d['l1_gn']:>10.5f} {d['edge_before']:>11.6f} "
                      f"{d['edge_plain']:>11.6f} {d['edge_gn']:>10.6f}")

    with open(os.path.join(args.out, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nCSV: {os.path.join(args.out, 'per_view.csv')}")
    print(f"JSON: {os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    main()
