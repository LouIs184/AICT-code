#!/usr/bin/env python3
"""2-3 step damped Gauss-Newton with an inference-time step rule (doc 23 §18).

No CNN is trained.  For the same views/x0/1x operator, compare:

* ``plain``: update along ``-g``;
* ``gn``   : update along ``-(J^T J + lambda I)^-1 g``.

At every step the step length is chosen **without GT** by a line search on
the propagation data term ``D(x)=0.5*mean((F(x)-target)^2)`` over a fixed
absolute step grid.  The same grid/rule is used for valid and 19/20.
Absorption L1 / RMSE / edge RMSE are recorded at every step to check whether a
decreasing propagation residual actually improves the absorption image.

Targets:

* ``real`` : y;
* ``synth``: F(x_gt) (diagnostic).

Example::

    python scripts/diag_iterative_gn_multistep.py \
      --config experiments/unet_varNF_residual.yaml \
      --checkpoint runs/UNet_varNF_Residual/checkpoints/model_at_epoch_040.dat \
      --list /tmp/valid_mix_100.txt \
      --heads-json Options/varNF_heads.json \
      --out runs/iter_gn3_valid --limit 100 --steps 3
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
from diag_iterative_gn import _jvp, _make_jt, _cg
from src.config import load_config
from src.models import FocalSpotMTF, MeasuredPhysics
from src.utils.io_utils import load_model


def _dval(x, target, obs, nf, a, mag):
    f = obs(x, nf, a, mag)
    d = 0.5 * (f - target).pow(2).mean()
    return float(d), float(((f - target).pow(2).mean()).sqrt())


def _abs_metrics(x, gt, mask):
    l1 = float((x - gt).abs().mean())
    rmse = float((x - gt).pow(2).mean().sqrt())
    m = mask.to(x.dtype)
    edge = float((((x - gt).pow(2) * m).sum() / m.sum().clamp_min(1)).sqrt())
    return l1, rmse, edge


def _cos(direction, x, gt):
    e = gt - x
    return float((direction * e).sum() /
                 (direction.norm() * e.norm()).clamp_min(1e-12))


def _line_search(x, direction, target, obs, nf, a, mag, grid):
    """Choose an absolute step length by minimizing D (no GT)."""
    dn = direction.flatten().norm().clamp_min(1e-12)
    d0, _ = _dval(x, target, obs, nf, a, mag)
    best_s = 0.0
    best_d = d0
    best_x = x
    for s in grid:
        xc = x + (float(s) / dn) * direction
        dc, _ = _dval(xc, target, obs, nf, a, mag)
        if dc < best_d:
            best_d = dc
            best_s = float(s)
            best_x = xc
    return best_s, best_d, best_x


def _run_trajectory(kind, x0, target, gt, mask, obs, nf, a, mag,
                    steps, grid, cg_iters, seed, step_rule='line',
                    fixed_step=0.001):
    x = x0
    out = []
    l1_0, rmse_0, edge_0 = _abs_metrics(x0, gt, mask)
    for k in range(steps):
        f, jt = _make_jt(obs, x, nf, a, mag)
        r = (f.detach() - target).detach()
        g = jt(r).detach()
        if kind == "gn":
            gen = torch.Generator(device=x.device)
            gen.manual_seed(seed + k)
            scale = 0.0
            for _ in range(2):
                v = torch.randn(x.shape, generator=gen, device=x.device,
                                dtype=x.dtype)
                vn = v.flatten().norm().clamp_min(1e-12)
                scale += float(_jvp(lambda z: obs(z, nf, a, mag), x, v)
                               .flatten().pow(2).sum() / (vn * vn))
            scale = max(scale / 2.0, 1e-12)
            lam = 0.001 * scale

            def matvec(v):
                return jt(_jvp(lambda z: obs(z, nf, a, mag), x, v)) + lam * v

            direction = _cg(-g, matvec, cg_iters)
        elif kind == "plain":
            direction = -g
        else:
            raise ValueError(kind)

        cos = _cos(direction, x, gt)
        if step_rule == 'fixed':
            dn = direction.flatten().norm().clamp_min(1e-12)
            s = float(fixed_step)
            x_new = x + (s / dn) * direction
            d_new, _ = _dval(x_new, target, obs, nf, a, mag)
        else:
            s, d_new, x_new = _line_search(x, direction, target, obs, nf, a,
                                           mag, grid)
        d_old, rms_old = _dval(x, target, obs, nf, a, mag)
        l1, rmse, edge = _abs_metrics(x_new, gt, mask)
        out.append({
            "step": k + 1,
            "method": kind,
            "D_before": d_old,
            "D_after": d_new,
            "rms_before": rms_old,
            "s": s,
            "cos": cos,
            "L1_before": l1_0 if k == 0 else None,
            "L1": l1,
            "RMSE": rmse,
            "edge": edge,
            "L1_init": l1_0,
            "RMSE_init": rmse_0,
            "edge_init": edge_0,
        })
        x = x_new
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
    ap.add_argument("--pad", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--targets", default="real,synth")
    ap.add_argument("--methods", default="gn,plain")
    ap.add_argument("--cg-iters", type=int, default=10)
    ap.add_argument("--step-grid", default="0.0005,0.001,0.002,0.004,0.008,0.016")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--step-rule", choices=["line", "fixed"], default="line")
    ap.add_argument("--fixed-step", type=float, default=0.001)
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc, mc = cfg.data, cfg.model
    clip = float(dc.norm_clip_max)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    grid = [float(v) for v in args.step_grid.split(",") if v.strip()]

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
            for tag in targets:
                target = (y[j:j + 1] if tag == "real"
                          else fgt[j:j + 1].detach())
                for method in methods:
                    traj = _run_trajectory(
                        method, xj, target, gtj, maskj, obs, nfj, aj, magj,
                        args.steps, grid, args.cg_iters, args.seed + seen * 17,
                        step_rule=args.step_rule,
                        fixed_step=args.fixed_step)
                    for rec in traj:
                        rec.update({
                            "target": tag,
                            "head": batch["head"][j]
                            if isinstance(batch["head"], list)
                            else batch["head"],
                            "view": int(batch["view"][j]),
                        })
                        rows.append(rec)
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

    summary = {"by": {}}
    print(f"\nsteps={args.steps} grid={grid} cg_iters={args.cg_iters}")
    print(f"{'target':>7} {'method':>7} {'step':>4} {'head':>5} {'n':>4} "
          f"{'D_before':>9} {'D_after':>9} {'s':>8} {'cos':>7} "
          f"{'L1_init':>9} {'L1':>9} {'edge_init':>9} {'edge':>9}")
    for tag in targets:
        for method in methods:
            for k in range(1, args.steps + 1):
                sub = [r for r in rows if r["target"] == tag
                       and r["method"] == method and r["step"] == k]
                for head in sorted({r["head"] for r in sub}) + ["all"]:
                    ss = sub if head == "all" else [r for r in sub
                                                    if r["head"] == head]
                    if not ss:
                        continue
                    d = {key: float(np.mean([r[key] for r in ss])) for key in
                         ("D_before", "D_after", "s", "cos", "L1_init",
                          "L1", "edge_init", "edge", "RMSE", "RMSE_init")}
                    d["n"] = len(ss)
                    d["frac_D_down"] = float(np.mean(
                        [r["D_after"] < r["D_before"] for r in ss]))
                    d["frac_L1_better_init"] = float(np.mean(
                        [r["L1"] < r["L1_init"] for r in ss]))
                    summary["by"].setdefault(
                        f"{tag}|{method}|{k}", {})[head] = d
                    print(f"{tag:>7} {method:>7} {k:>4} {head:>5} "
                          f"{len(ss):>4} {d['D_before']:>9.5f} "
                          f"{d['D_after']:>9.5f} {d['s']:>8.5f} "
                          f"{d['cos']:>7.3f} {d['L1_init']:>9.6f} "
                          f"{d['L1']:>9.6f} {d['edge_init']:>9.6f} "
                          f"{d['edge']:>9.6f}")

    with open(os.path.join(args.out, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nCSV: {os.path.join(args.out, 'per_view.csv')}")
    print(f"JSON: {os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    main()
