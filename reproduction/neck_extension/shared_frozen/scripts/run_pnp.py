#!/usr/bin/env python3
"""Physical data step + frozen denoiser, alternating (GPT doc 25 §3).

From ``z_0 = B(s)`` each round does

    r_k  = F_NF(z_k) - y
    Δu_k = -(J_k^T J_k + ρ_k I)^{-1} J_k^T r_k          (damped GN, CG)
    u_k  = z_k + α_k Δu_k                                (line search, zero allowed)
    z_{k+1} = D_θ(u_k, σ)                                (frozen denoiser)

``F_NF`` is the same :class:`MeasuredPhysics` as the doc-23 diagnostics
(real NF, focal spot, reflect pad, post-log data term).  The step grid must
contain 0 so the data step can be rejected.

Modes (the doc-25 comparison table):

* ``--mode pnp``      physical step then denoiser (proposed);
* ``--mode phys``     physical step only      (--no-denoise);
* ``--mode denoise``  denoiser only           (--no-phys).

Smoke checks from doc 25: outputs are finite; ``--mode denoise`` equals a
pure denoiser; ``--no-denoise`` equals a pure physics iteration; a
zero-initialised denoiser is the identity, so it reproduces ``phys``.

The data step is either damped Gauss-Newton (``--data-step gn``), the plain
gradient (``plain``) or the doc-23 mid-band fixed step (``mid``, 0.032).

Example::

    python scripts/run_pnp.py --config experiments/pnp_varNF.yaml \
      --list varNF_list/valid_varNF_views.txt --out runs/pnp_valid_gn \
      --mode pnp --data-step gn --steps 3 --sigma-rel 1.0 --limit 100
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diag_iterative_bands import _filter_residual
from diag_iterative_gn import _make_jt
from diag_iterative_targets import PairDataset
from pnp_common import (absorption_metrics, anchored_objective,
                        build_denoiser, build_observation, gn_direction,
                        line_search, load_recovery, make_band_masks,
                        recovery_forward)
from src.config import load_pnp_config
from src.data.correction_reader import head_from_path
from src.losses import SSIM
from src.models import build_corrector_from_checkpoint
from src.models.iterative import IterativeCNN, physics_grad, make_feature


def _cnn_data_step(model, ckpt, obs, x, s, y, nf, a, mag):
    g = physics_grad(x, obs, nf, a, mag, y)
    log_nf = (nf.log() - ckpt["nf_log_mean"]) / ckpt["nf_log_std"]
    with torch.no_grad():
        u = x + model(make_feature(x, s, g / ckpt["grad_rms"], log_nf))
        d0 = anchored_objective(x, x, y, obs, nf, a, mag, 0.0)
        d1 = anchored_objective(u, x, y, obs, nf, a, mag, 0.0)
    return u, dict(s=(u-x).norm().item(), zero_step=False,
                   dir_norm=g.norm().item(), lam=0.0, D_before=d0, D_after=d1)


def _denoise(model, u, sigma):
    with torch.no_grad():
        sig = torch.full((u.size(0),), float(sigma), device=u.device,
                         dtype=u.dtype)
        return model(u, sig)


def _data_step(obs, z, y, nf, a, mag, cfg, masks, seed):
    """One physical update from ``z``; returns ``(u, info)``."""
    info = {"s": 0.0, "zero_step": False, "dir_norm": 0.0, "lam": 0.0,
            "D_before": 0.0, "D_after": 0.0}
    if cfg.data_step == "mid":
        # Doc-23 mid-band update: fixed absolute step along -J^T(mid r).
        f, jt = _make_jt(obs, z, nf, a, mag)
        r = (f.detach() - y).detach()
        g = jt(_filter_residual(r, masks["mid"])).detach()
        dn = g.flatten().norm().clamp_min(1e-12)
        u = z - (float(cfg.mid_step) / dn) * g
        d0 = anchored_objective(z, z, y, obs, nf, a, mag, 0.0)
        d1 = anchored_objective(u, z, y, obs, nf, a, mag, 0.0)
        info.update(s=float(cfg.mid_step), dir_norm=float(dn),
                    D_before=d0, D_after=d1)
        return u, info

    direction, _, lam = gn_direction(
        obs, z, y, nf, a, mag, kind=cfg.data_step,
        damping_rel=cfg.damping_rel, cg_iters=cfg.cg_iters, seed=seed)
    dn = direction.flatten().norm().clamp_min(1e-12)
    if cfg.use_line_search:
        s_abs, d0, d1, u, zero = line_search(
            z, direction, y, obs, nf, a, mag, cfg.step_grid, lam)
    else:
        s_abs = float(cfg.fixed_step)
        u = z + (s_abs / dn) * direction
        d0 = anchored_objective(z, z, y, obs, nf, a, mag, lam)
        d1 = anchored_objective(u, z, y, obs, nf, a, mag, lam)
        zero = False
    info.update(s=s_abs, zero_step=bool(zero), dir_norm=float(dn),
                D_before=d0, D_after=d1, lam=float(lam))
    return u, info


def _metric_row(pred, gt, flat_pct, ssim_fn, tag):
    m = absorption_metrics(pred, gt, flat_pct)
    row = {k: float(t[0].item()) for k, t in m.items()}
    row["ssim"] = float(ssim_fn(pred, gt).item())
    row["stage"] = tag
    return row


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--list", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["pnp", "phys", "denoise"],
                    default=None, help="Overrides pnp.do_phys/do_denoise")
    ap.add_argument("--data-step", choices=["gn", "plain", "mid", "cnn"],
                    default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--damping-rel", type=float, default=None)
    ap.add_argument("--cg-iters", type=int, default=None)
    ap.add_argument("--step-grid", default=None,
                    help="Comma separated absolute steps (include 0)")
    ap.add_argument("--no-line-search", action="store_true")
    ap.add_argument("--fixed-step", type=float, default=None)
    ap.add_argument("--mid-step", type=float, default=None)
    ap.add_argument("--sigma", type=float, default=None,
                    help="Absolute denoiser strength (normalized units)")
    ap.add_argument("--sigma-rel", type=float, default=None,
                    help="Multiplier of sigma_hat from the denoiser ckpt")
    ap.add_argument("--denoise-checkpoint", default=None)
    ap.add_argument("--recovery-checkpoint", default=None)
    ap.add_argument("--init", choices=["unet", "smo"], default="unet")
    ap.add_argument("--denoise-every", type=int, default=1,
                    help="Apply the denoiser after every N updates")
    ap.add_argument("--corrector-checkpoint", default=None)
    ap.add_argument("--cnn-checkpoint", default=None,
                    help="Required for --data-step cnn")
    ap.add_argument("--heads-json", default=None)
    ap.add_argument("--y-file", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--flat-percentile", type=float, default=None)
    ap.add_argument("--save-raw", default=None)
    ap.add_argument("--save-steps", default="",
                    help="Comma separated step indices to export")
    args = ap.parse_args()

    cfg = load_pnp_config(args.config)
    if args.mode:
        cfg.pnp.do_phys = args.mode != "denoise"
        cfg.pnp.do_denoise = args.mode != "phys"
    if args.data_step:
        cfg.pnp.data_step = args.data_step
    if cfg.pnp.data_step == "cnn":
        if not args.cnn_checkpoint:
            ap.error("--data-step cnn requires --cnn-checkpoint")
        cfg.pnp.use_line_search = False
    if args.steps is not None:
        cfg.pnp.steps = int(args.steps)
    if args.damping_rel is not None:
        cfg.pnp.damping_rel = float(args.damping_rel)
    if args.cg_iters is not None:
        cfg.pnp.cg_iters = int(args.cg_iters)
    if args.step_grid:
        cfg.pnp.step_grid = [float(v) for v in args.step_grid.split(",")
                             if v.strip()]
    if args.no_line_search or cfg.pnp.data_step == "cnn":
        cfg.pnp.use_line_search = False
    if args.fixed_step is not None:
        cfg.pnp.fixed_step = float(args.fixed_step)
    if args.mid_step is not None:
        cfg.pnp.mid_step = float(args.mid_step)
    if args.flat_percentile is not None:
        cfg.pnp.flat_percentile = float(args.flat_percentile)
    if args.list:
        cfg.data.list_txt = args.list
    if args.heads_json:
        cfg.data.heads_json = args.heads_json
    if args.y_file:
        cfg.data.y_file = args.y_file
    if args.recovery_checkpoint:
        cfg.recovery.checkpoint = args.recovery_checkpoint
    if args.denoise_checkpoint:
        cfg.denoise.checkpoint = args.denoise_checkpoint
    if args.batch_size:
        cfg.data.batch_size = int(args.batch_size)

    K = int(cfg.pnp.steps)
    if args.denoise_every < 1:
        ap.error("--denoise-every must be positive")
    if K < 1:
        sys.exit("pnp.steps must be >= 1")
    if cfg.pnp.do_phys and not cfg.pnp.do_denoise:
        mode = "phys"
    elif cfg.pnp.do_denoise and not cfg.pnp.do_phys:
        mode = "denoise"
    else:
        mode = "pnp"
    grid = [float(v) for v in cfg.pnp.step_grid]
    if cfg.pnp.do_phys and cfg.pnp.data_step != "mid" and \
            cfg.pnp.use_line_search and not any(v == 0 for v in grid):
        grid = [0.0] + grid
    save_steps = [int(v) for v in args.save_steps.split(",") if v.strip()]
    if any(k < 1 or k > K for k in save_steps):
        sys.exit(f"--save-steps must be within 1..{K}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ds = PairDataset(cfg.data.list_txt, cfg.data.y_file, cfg.data.clip_max,
                     cfg.data.crop_rows, cfg.data.crop_cols,
                     tuple(cfg.data.view_shape), cfg.data.heads_json)
    if args.limit:
        ds.rows = ds.rows[:args.limit]
    loader = DataLoader(ds, batch_size=cfg.data.batch_size, shuffle=False,
                        num_workers=cfg.data.num_workers, pin_memory=True)

    if args.init == "unet":
        rec_model, bcfg = load_recovery(cfg.recovery.config,
                                        cfg.recovery.checkpoint, device)
    recovery_checkpoint = (os.path.abspath(cfg.recovery.checkpoint)
                           if args.init == "unet" else None)
    obs = build_observation(cfg.observation, cfg.data.clip_max, device)
    if args.corrector_checkpoint:
        ckpt = torch.load(args.corrector_checkpoint, map_location="cpu")
        if int(ckpt["pad"]) != obs.pad or float(ckpt["clip_max"]) != obs.clip_max:
            raise ValueError("Corrector and observation settings differ")
        obs.corrector = build_corrector_from_checkpoint(args.corrector_checkpoint, device)
        obs.corrector.eval().requires_grad_(False)
    if cfg.pnp.data_step == "cnn":
        cnn_ckpt = torch.load(args.cnn_checkpoint, map_location="cpu")
        if cnn_ckpt["grad_mode"] != "real" or cnn_ckpt.get("grad_band", "full") != "full":
            raise ValueError("CNN update requires a full-gradient checkpoint")
        arch = cnn_ckpt["arch"]
        cnn = IterativeCNN(in_chl=arch["in_chl"], channels=arch["channels"]).to(device)
        cnn.load_state_dict(cnn_ckpt["state_dict"])
        cnn.eval()

    sigma = 0.0
    den_model = None
    den_ckpt = {}
    if cfg.pnp.do_denoise:
        den_model, den_ckpt = build_denoiser(cfg.denoise.checkpoint, device)
        sigma_hat = float(den_ckpt["sigma_hat"])
        if args.sigma is not None:
            sigma = float(args.sigma)
        elif args.sigma_rel is not None:
            sigma = float(args.sigma_rel) * sigma_hat
        elif float(cfg.pnp.sigma) > 0:
            sigma = float(cfg.pnp.sigma)
        else:
            sigma = float(cfg.pnp.sigma_rel) * sigma_hat
        print(f"denoiser: {cfg.denoise.checkpoint}")
        print(f"sigma_hat {sigma_hat:.6e}; PnP sigma {sigma:.6e} "
              f"({sigma / max(sigma_hat, 1e-12):.3f} x sigma_hat)")
    print(f"mode={mode} data_step={cfg.pnp.data_step} steps={K} "
          f"line_search={cfg.pnp.use_line_search}")
    print(f"initialization: {args.init}; recovery: {recovery_checkpoint}")

    ssim_fn = SSIM(data_range=1.0).to(device)
    clip = float(cfg.data.clip_max)
    flat_pct = float(cfg.pnp.flat_percentile)

    # Optional raw export (same layout as eval_iterative.py).
    # PairDataset has no ``heads`` attribute: derive the per-head view counts
    # from the (possibly truncated) rows, and remember the expected view order
    # so the export can be checked against the actual iteration order.
    raw = None
    written_views = {}
    expected_views = {}
    if args.save_raw:
        os.makedirs(args.save_raw, exist_ok=True)
        counts = {}
        for _, lab, vidx in ds.rows:
            h = head_from_path(lab)
            counts[h] = counts.get(h, 0) + 1
            expected_views.setdefault(h, []).append(int(vidx))
        hgt = ds.view_shape[0] - 2 * int(cfg.data.crop_rows)
        wgt = ds.view_shape[1] - 2 * int(cfg.data.crop_cols)
        names = ["input", "gt", "x0", "final"]
        names += [f"pred_step{k}" for k in save_steps if k != K]
        raw = {"counts": counts, "pos": {h: 0 for h in counts}, "mm": {}}
        for h, n in counts.items():
            d = os.path.join(args.save_raw, h, "dose_1e8")
            os.makedirs(d, exist_ok=True)
            for name in names:
                raw["mm"][(h, name)] = np.memmap(
                    os.path.join(d, f"{name}.raw"), dtype="<f4", mode="w+",
                    shape=(n, hgt, wgt))

    rows = []
    step_rows = []
    masks = None
    seen = 0
    for batch in loader:
        s = batch["s"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        nf = batch["nf"].to(device, non_blocking=True).reshape(-1)
        a = batch["pixel_size"].to(device, non_blocking=True).reshape(-1)
        mag = batch["mag"].to(device, non_blocking=True).reshape(-1)
        heads = batch["head"]
        if isinstance(heads, str):
            heads = [heads]
        x0 = s if args.init == "smo" else recovery_forward(rec_model, s, bcfg.model)
        if masks is None:
            masks = make_band_masks(cfg.pnp, x0.shape[-2], x0.shape[-1], device)

        for j in range(x0.size(0)):
            z = x0[j:j + 1].clone()
            gtj = gt[j:j + 1]
            yj = y[j:j + 1]
            fj = (nf[j:j + 1], a[j:j + 1], mag[j:j + 1])
            head = heads[j]

            x0_row = _metric_row(z, gtj, flat_pct, ssim_fn, "x0")
            states = {}
            for k in range(1, K + 1):
                if cfg.pnp.do_phys and cfg.pnp.data_step == "cnn":
                    u, info = _cnn_data_step(cnn, cnn_ckpt, obs, z, s[j:j+1],
                                             yj, *fj)
                elif cfg.pnp.do_phys:
                    u, info = _data_step(obs, z, yj, *fj, cfg.pnp, masks,
                                         args.seed + seen * 17 + k)
                else:
                    u = z
                    info = {"s": 0.0, "zero_step": False, "dir_norm": 0.0,
                            "lam": 0.0, "D_before": 0.0, "D_after": 0.0}
                if cfg.pnp.do_denoise and k % args.denoise_every == 0:
                    z_next = _denoise(den_model, u, sigma)
                else:
                    z_next = u

                u_row = _metric_row(u, gtj, flat_pct, ssim_fn, "after_phys")
                z_row = _metric_row(z_next, gtj, flat_pct, ssim_fn,
                                    "after_denoise")
                step_rows.append({
                    "head": head, "view": int(batch["view"][j]), "step": k,
                    "s": info["s"], "zero_step": int(info["zero_step"]),
                    "dir_norm": info["dir_norm"], "lam": info["lam"],
                    "D_before": info["D_before"], "D_after": info["D_after"],
                    "dn_update": float((z_next - u).abs().mean().item()),
                    **{f"phys_{key}": u_row[key] for key in
                       ("l1", "rmse", "psnr", "edge", "flat_hp", "ssim")},
                    **{f"den_{key}": z_row[key] for key in
                       ("l1", "rmse", "psnr", "edge", "flat_hp", "ssim")},
                })
                z = z_next
                states[k] = z

            fin_row = _metric_row(z, gtj, flat_pct, ssim_fn, "final")
            rows.append({"head": head, "view": int(batch["view"]),
                         "x0": x0_row, "final": fin_row})

            if raw is not None:
                pos = raw["pos"][head]
                for name, t in (("input", s[j:j + 1]), ("gt", gtj),
                                ("x0", x0[j:j + 1]), ("final", z)):
                    raw["mm"][(head, name)][pos] = (
                        t[0, 0] * clip).detach().cpu().numpy().astype("<f4")
                for k in save_steps:
                    if k == K:
                        continue
                    t = states[k]
                    raw["mm"][(head, f"pred_step{k}")][pos] = (
                        t[0, 0] * clip).detach().cpu().numpy().astype("<f4")
                written_views.setdefault(head, []).append(
                    int(batch["view"][j]))
                raw["pos"][head] = pos + 1
            seen += 1
        print(f"  {seen}/{len(ds)}", end="\r", flush=True)

    if not rows:
        sys.exit("no views evaluated")
    print()

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "per_view.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["head", "view"] + [f"x0_{k}" for k in
                                       ("l1", "rmse", "psnr", "edge",
                                        "flat_hp", "ssim")]
                   + [f"final_{k}" for k in
                      ("l1", "rmse", "psnr", "edge", "flat_hp", "ssim")])
        for r in rows:
            w.writerow([r["head"], r["view"]]
                       + [r["x0"][k] for k in
                          ("l1", "rmse", "psnr", "edge", "flat_hp", "ssim")]
                       + [r["final"][k] for k in
                          ("l1", "rmse", "psnr", "edge", "flat_hp", "ssim")])
    with open(os.path.join(args.out, "per_step.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(step_rows[0].keys()))
        w.writeheader()
        w.writerows(step_rows)

    keys = ("l1", "rmse", "psnr", "edge", "flat_hp", "ssim")
    summary = {
        "mode": mode, "data_step": cfg.pnp.data_step, "steps": K,
        "denoise_every": args.denoise_every,
        "line_search": bool(cfg.pnp.use_line_search),
        "sigma": sigma, "sigma_rel": (sigma / float(den_ckpt["sigma_hat"])
                                      if den_ckpt else None),
        "init": args.init, "recovery_checkpoint": recovery_checkpoint,
        "cnn_checkpoint": args.cnn_checkpoint,
        "corrector_checkpoint": args.corrector_checkpoint,
        "denoiser_checkpoint": (os.path.abspath(cfg.denoise.checkpoint)
                                if den_ckpt else None),
        "list": os.path.abspath(cfg.data.list_txt),
        "views": len(rows), "by_head": {},
        # Record the *effective* settings: the line-search grid and the data
        # step are frequently overridden on the CLI, and without them a later
        # reader cannot tell which step cap was actually used.
        "settings": {
            "step_grid": [float(v) for v in grid],
            "use_line_search": bool(cfg.pnp.use_line_search),
            "fixed_step": float(cfg.pnp.fixed_step),
            "mid_step": float(cfg.pnp.mid_step),
            "damping_rel": float(cfg.pnp.damping_rel),
            "cg_iters": int(cfg.pnp.cg_iters),
            "flat_percentile": flat_pct,
        },
        "argv": list(sys.argv),
    }
    print(f"\n{'head':>5} {'n':>5} {'L1_x0':>10} {'L1_pnp':>10} "
          f"{'PSNR_x0':>9} {'PSNR_p':>9} {'SSIM_x0':>8} {'SSIM_p':>8} "
          f"{'edge_x0':>10} {'edge_p':>10} {'flat_x0':>10} {'flat_p':>10}")
    summary["by_head"] = {}
    for head in sorted({r["head"] for r in rows}) + ["all"]:
        sub = rows if head == "all" else [r for r in rows if r["head"] == head]
        d = {}
        for key in keys:
            d[f"x0_{key}"] = float(np.mean([r["x0"][key] for r in sub]))
            d[f"final_{key}"] = float(np.mean([r["final"][key] for r in sub]))
        d["views"] = len(sub)
        d["frac_l1_improve"] = float(np.mean(
            [r["final"]["l1"] < r["x0"]["l1"] for r in sub]))
        d["frac_edge_improve"] = float(np.mean(
            [r["final"]["edge"] < r["x0"]["edge"] for r in sub]))
        summary["by_head"][head] = d
        print(f"{head:>5} {len(sub):>5} {d['x0_l1']:>10.6f} "
              f"{d['final_l1']:>10.6f} {d['x0_psnr']:>9.3f} "
              f"{d['final_psnr']:>9.3f} {d['x0_ssim']:>8.4f} "
              f"{d['final_ssim']:>8.4f} {d['x0_edge']:>10.6f} "
              f"{d['final_edge']:>10.6f} {d['x0_flat_hp']:>10.6f} "
              f"{d['final_flat_hp']:>10.6f}")

    summary["per_step"] = {}
    print(f"\n{'step':>4} {'n':>5} {'L1_phys':>10} {'L1_den':>10} "
          f"{'edge_phys':>10} {'edge_den':>10} {'flat_den':>10} "
          f"{'D_before':>9} {'D_after':>9} {'s':>8} {'zero':>6}")
    for k in range(1, K + 1):
        sub = [r for r in step_rows if r["step"] == k]
        d = {
            "views": len(sub),
            "phys_l1": float(np.mean([r["phys_l1"] for r in sub])),
            "den_l1": float(np.mean([r["den_l1"] for r in sub])),
            "phys_edge": float(np.mean([r["phys_edge"] for r in sub])),
            "den_edge": float(np.mean([r["den_edge"] for r in sub])),
            "den_flat_hp": float(np.mean([r["den_flat_hp"] for r in sub])),
            "D_before": float(np.mean([r["D_before"] for r in sub])),
            "D_after": float(np.mean([r["D_after"] for r in sub])),
            "s": float(np.mean([r["s"] for r in sub])),
            "zero_frac": float(np.mean([r["zero_step"] for r in sub])),
            "dn_update": float(np.mean([r["dn_update"] for r in sub])),
        }
        summary["per_step"][str(k)] = d
        print(f"{k:>4} {len(sub):>5} {d['phys_l1']:>10.6f} "
              f"{d['den_l1']:>10.6f} {d['phys_edge']:>10.6f} "
              f"{d['den_edge']:>10.6f} {d['den_flat_hp']:>10.6f} "
              f"{d['D_before']:>9.5f} {d['D_after']:>9.5f} "
              f"{d['s']:>8.5f} {d['zero_frac']:>6.2f}")

    with open(os.path.join(args.out, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if raw is not None:
        # The memmaps are append-only: if the iteration order differed from
        # the list order the rows would silently be permuted.
        for h in expected_views:
            if written_views.get(h) != expected_views[h]:
                raise RuntimeError(
                    f"raw export order for head {h} does not match the view "
                    f"list; expected {expected_views[h]}, "
                    f"got {written_views.get(h)}")
        for h, n in raw["counts"].items():
            if raw["pos"][h] != n:
                raise RuntimeError(
                    f"raw export for head {h} wrote {raw['pos'][h]} views, "
                    f"expected {n}")
        for mm in raw["mm"].values():
            mm.flush()
        with open(os.path.join(args.save_raw, "meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump({
                "mode": mode, "data_step": cfg.pnp.data_step, "steps": K,
                "denoise_every": args.denoise_every,
                "step_grid": [float(v) for v in grid],
                "use_line_search": bool(cfg.pnp.use_line_search),
                "argv": list(sys.argv),
                "sigma": sigma, "clip_max": clip,
                "init": args.init, "recovery_checkpoint": recovery_checkpoint,
                "cnn_checkpoint": args.cnn_checkpoint,
                "denoiser_checkpoint": (os.path.abspath(
                    cfg.denoise.checkpoint) if den_ckpt else None),
                "views": raw["counts"], "shape": [hgt, wgt],
                "dtype": "float32", "byte_order": "little-endian",
                "order": "row-major; physical units = normalized * clip_max",
                "files": ["input", "gt", "x0", "final"] + [
                    f"pred_step{k}" for k in save_steps if k != K],
            }, f, indent=2)
        print(f"raw: {args.save_raw}")

    print(f"\nCSV: {os.path.join(args.out, 'per_view.csv')}")
    print(f"JSON: {os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    main()
