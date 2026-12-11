#!/usr/bin/env python3
"""Check whether the corrected operator moves a restoration prediction toward GT.

Uses a trained residual UNet (arm B) and a frozen correction network.  For each
view it compares the physics gradients of the original and corrected operators,
then applies matched-norm updates (same update norm for both) and measures the
error to GT.

Example::

    python scripts/grad_direction_diag.py \
      --recovery-config experiments/unet_varNF_residual.yaml \
      --recovery-checkpoint runs/UNet_varNF_Residual/checkpoints/model_at_epoch_040.dat \
      --corrector-checkpoint runs/Corrector_varNF_unet3/checkpoints/best.dat \
      --list varNF_list/valid_varNF_views.txt \
      --cache cache/varNF_correction/valid \
      --out runs/grad_diag
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.data.correction_reader import CorrectionReader
from src.models import (UNet2d, UNet2dDeepSuperviser, DenseUNet2d,
                        PhysConsistency, build_corrector_from_checkpoint)
from src.models.operator_correction import rms
from src.utils.io_utils import load_model
from torch.utils.data import DataLoader

MODEL_MAP = {
    "UNet2d": UNet2d,
    "UNet2dDeepSuperviser": UNet2dDeepSuperviser,
    "DenseUNet2d": DenseUNet2d,
}


def _build_recovery_model(mc):
    cls = MODEL_MAP.get(mc.name)
    if cls is None:
        raise ValueError(f"unknown model: {mc.name}")
    return cls(in_chl=mc.in_chl, out_chl=mc.out_chl, model_chl=mc.model_chl,
               artifact_output=mc.artifact_output,
               residual_output=mc.residual_output,
               output_activation=mc.output_activation,
               residual_init=mc.residual_init)


def _forward_recovery(model, input_t, mc):
    pred = model(input_t)
    if isinstance(pred, (tuple, list)):
        pred = pred[0] if mc.artifact_output else pred[-1]
    return pred


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recovery-config", required=True)
    ap.add_argument("--recovery-checkpoint", required=True)
    ap.add_argument("--corrector-checkpoint", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--heads-json", default=None)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--step-fracs", default="0.003,0.01,0.03",
                    help="Comma-separated update sizes as a fraction of "
                         "||x_pred - x_gt||_2")
    ap.add_argument("--fd-check", type=int, default=0,
                    help="Finite-difference check of the corrected-operator "
                         "gradient on the first N views (0=off); runs in float64")
    ap.add_argument("--fd-eps", type=float, default=1e-6,
                    help="Finite-difference step along a random unit direction "
                         "(float64 check)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.recovery_config)
    dc, mc = cfg.data, cfg.model
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    fracs = [float(v) for v in args.step_fracs.split(",") if v.strip()]
    if not fracs:
        sys.exit("--step-fracs is empty")

    ds = CorrectionReader(
        list_txt=args.list,
        cache_dir=args.cache,
        ref_file=dc.phys_file or "proj_pbi.raw",
        norm_clip_max=float(dc.norm_clip_max),
        crop_rows=int(dc.crop_rows),
        crop_cols=int(dc.crop_cols),
        pad=int(cfg.physics.pad),
        view_shape=tuple(dc.view_shape),
        heads_json=args.heads_json or dc.heads_json,
        with_input=True,
    )
    if args.limit:
        ds.rows = ds.rows[: args.limit]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    recovery = _build_recovery_model(mc)
    ckpt = torch.load(args.recovery_checkpoint, map_location="cpu")
    recovery = load_model(recovery, ckpt).to(device).eval()

    corr_ckpt = torch.load(args.corrector_checkpoint, map_location="cpu")
    if "pad" in corr_ckpt and int(corr_ckpt["pad"]) != int(cfg.physics.pad):
        sys.exit(
            f"corrector was trained with pad={corr_ckpt['pad']}, but the "
            f"recovery config uses physics.pad={cfg.physics.pad}")
    if "clip_max" in corr_ckpt and abs(
            float(corr_ckpt["clip_max"]) - float(dc.norm_clip_max)) > 1e-9:
        sys.exit(
            f"corrector clip_max={corr_ckpt['clip_max']}, but the recovery "
            f"config uses norm_clip_max={dc.norm_clip_max}")

    base = PhysConsistency(float(dc.norm_clip_max), cfg.physics.pad).to(device)
    base.eval()
    corrector = build_corrector_from_checkpoint(
        args.corrector_checkpoint, device=device)

    rho_clip = float(cfg.physics.rho_clip)
    rows = []
    gt_stats = []
    fd_results = []
    skipped = {"zero_err": 0, "zero_grad_low": 0, "zero_grad_corr": 0}
    views_seen = 0

    def op_rho_value(x_in, m, nf, sig, use_corr):
        p_low = base(x_in, nf)
        if use_corr:
            p, _ = corrector(x_in, p_low, nf)
        else:
            p = p_low

        if cfg.physics.normalize_by_signal:
            rho = rms(p - m) / sig
            if rho_clip > 0:
                rho = rho.clamp(max=rho_clip)
        else:
            rho = (p - m).abs().flatten(1).mean(1)
        return rho

    def op_rho_grad(x_in, m, nf, sig, use_corr):
        x = x_in.detach().clone().requires_grad_(True)
        rho = op_rho_value(x, m, nf, sig, use_corr)
        loss = rho.mean()
        grad, = torch.autograd.grad(loss, x, create_graph=False)
        return rho.detach(), grad.detach()

    def run_fd_check(x_pred, m, nf, sig, n_views, eps):
        """Compare autograd and central differences in float64.

        The deployed path is float32, but a float32 central difference at a
        small enough step is dominated by rounding; float64 isolates the
        implementation gradient from that numerical noise.
        """
        corr_d = copy.deepcopy(corrector).double()
        out = []

        def rho_double(x_in, m_j, nf_j, sig_j):
            p_low = base(x_in, nf_j)
            p, _ = corr_d(x_in, p_low, nf_j)
            r = rms(p - m_j) / sig_j
            if rho_clip > 0:
                r = r.clamp(max=rho_clip)
            return r

        for j in range(min(n_views, x_pred.size(0))):
            x0 = x_pred[j:j + 1].double()
            m_j = m[j:j + 1].double()
            nf_j = nf[j:j + 1].double()
            sig_j = sig[j:j + 1].double()
            v = torch.randn_like(x0, dtype=torch.float64)
            v = v / v.norm().clamp_min(1e-12)

            xg = x0.clone().requires_grad_(True)
            rho = rho_double(xg, m_j, nf_j, sig_j)
            g, = torch.autograd.grad(rho.mean(), xg)
            autograd_deriv = float((g * v).sum().item())

            with torch.no_grad():
                lp = float(rho_double(x0 + eps * v, m_j, nf_j, sig_j).mean().item())
                lm = float(rho_double(x0 - eps * v, m_j, nf_j, sig_j).mean().item())
            fd = (lp - lm) / (2.0 * eps)
            rel = abs(autograd_deriv - fd) / max(abs(fd), 1e-9)
            out.append({
                "view": int(j),
                "autograd": autograd_deriv,
                "finite_diff": fd,
                "rel_err": rel,
            })
        return out

    for bi, batch in enumerate(loader):
        input_t = batch["input"].to(device, non_blocking=True)
        gt = batch["x"].to(device, non_blocking=True)
        m = batch["p_ref"].to(device, non_blocking=True)
        nf = batch["nf"].to(device, non_blocking=True)
        heads = batch["head"]
        if isinstance(heads, str):
            heads = [heads]

        with torch.no_grad():
            pred = _forward_recovery(recovery, input_t, mc)
            sig = rms(m - gt).clamp_min(1e-6)

        if bi == 0 and args.fd_check > 0:
            fd_results = run_fd_check(pred, m, nf, sig, args.fd_check,
                                      args.fd_eps)
            for r in fd_results:
                print(f"  FD check (float64) view {r['view']}: autograd "
                      f"{r['autograd']:.6e}  finite-diff "
                      f"{r['finite_diff']:.6e}  rel {r['rel_err']:.3e}")

        rho0, g0 = op_rho_grad(pred, m, nf, sig, use_corr=False)
        rho1, g1 = op_rho_grad(pred, m, nf, sig, use_corr=True)
        gt_rho0, gt_g0 = op_rho_grad(gt, m, nf, sig, use_corr=False)
        gt_rho1, gt_g1 = op_rho_grad(gt, m, nf, sig, use_corr=True)

        for j in range(pred.size(0)):
            global_i = bi * args.batch_size + j
            if global_i >= len(ds.rows):
                break
            view_idx = ds.rows[global_i][2]
            head = heads[j]
            views_seen += 1

            diff = pred[j:j + 1] - gt[j:j + 1]
            err_before = float(rms(diff).item())
            err_before_l2 = float(diff.flatten().norm().item())
            n0 = float(g0[j].norm().item())
            n1 = float(g1[j].norm().item())
            denom = max(n0 * n1, 1e-12)
            cos = float((g0[j] * g1[j]).sum().item() / denom)
            gt_norm0 = float(gt_g0[j].norm().item())
            gt_norm1 = float(gt_g1[j].norm().item())

            gt_stats.append({
                "head": head, "view": view_idx,
                "gt_rho0": float(gt_rho0[j].item()),
                "gt_rho1": float(gt_rho1[j].item()),
                "gt_norm0": gt_norm0,
                "gt_norm1": gt_norm1,
            })

            if err_before_l2 < 1e-12:
                skipped["zero_err"] += 1
                continue
            if n0 < 1e-12:
                skipped["zero_grad_low"] += 1
                continue
            if n1 < 1e-12:
                skipped["zero_grad_corr"] += 1
                continue

            for frac in fracs:
                # Matched update norm = frac * ||x_pred - x_gt||_2.
                delta = frac * err_before_l2
                u0 = pred[j:j + 1] - (delta / n0) * g0[j:j + 1]
                u1 = pred[j:j + 1] - (delta / n1) * g1[j:j + 1]
                err0 = float(rms(u0 - gt[j:j + 1]).item())
                err1 = float(rms(u1 - gt[j:j + 1]).item())
                err0_l2 = float((u0 - gt[j:j + 1]).flatten().norm().item())
                err1_l2 = float((u1 - gt[j:j + 1]).flatten().norm().item())
                rows.append({
                    "head": head,
                    "view": view_idx,
                    "frac": frac,
                    "rho0": float(rho0[j].item()),
                    "rho1": float(rho1[j].item()),
                    "cos": cos,
                    "norm0": n0,
                    "norm1": n1,
                    "err_before": err_before,
                    "err_before_l2": err_before_l2,
                    "err0": err0,
                    "err1": err1,
                    "err0_l2": err0_l2,
                    "err1_l2": err1_l2,
                    "gt_rho0": float(gt_rho0[j].item()),
                    "gt_rho1": float(gt_rho1[j].item()),
                    "gt_norm0": gt_norm0,
                    "gt_norm1": gt_norm1,
                })

        print(f"  {min((bi + 1) * args.batch_size, len(ds))}/{len(ds)}",
              end="\r", flush=True)

    print()
    if not rows:
        sys.exit(f"no valid gradient rows; skipped={skipped}")

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "per_view.csv")
    keys = ["head", "view", "frac", "rho0", "rho1", "cos", "norm0", "norm1",
            "err_before", "err_before_l2", "err0", "err1", "err0_l2",
            "err1_l2", "gt_rho0", "gt_rho1", "gt_norm0", "gt_norm1"]
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")

    summary = {"checkpoint": os.path.abspath(args.corrector_checkpoint),
               "recovery": os.path.abspath(args.recovery_checkpoint),
               "views_seen": views_seen,
               "skipped": skipped,
               "finite_diff": fd_results,
               "by_frac": {}}
    for frac in fracs:
        sub = [r for r in rows if r["frac"] == frac]
        if not sub:
            continue
        eb = np.asarray([r["err_before"] for r in sub])
        e0 = np.asarray([r["err0"] for r in sub])
        e1 = np.asarray([r["err1"] for r in sub])
        eb_l2 = np.asarray([r["err_before_l2"] for r in sub])
        e0_l2 = np.asarray([r["err0_l2"] for r in sub])
        e1_l2 = np.asarray([r["err1_l2"] for r in sub])
        summary["by_frac"][str(frac)] = {
            "views": len(sub),
            "mean_rho0": float(np.mean([r["rho0"] for r in sub])),
            "mean_rho1": float(np.mean([r["rho1"] for r in sub])),
            "mean_cos": float(np.mean([r["cos"] for r in sub])),
            "mean_err_before": float(eb.mean()),
            "mean_err_low": float(e0.mean()),
            "mean_err_corr": float(e1.mean()),
            "mean_ratio_low": float(np.mean(e0 / np.maximum(eb, 1e-12))),
            "mean_ratio_corr": float(np.mean(e1 / np.maximum(eb, 1e-12))),
            "mean_l2_ratio_low": float(np.mean(e0_l2 / np.maximum(eb_l2, 1e-12))),
            "mean_l2_ratio_corr": float(np.mean(e1_l2 / np.maximum(eb_l2, 1e-12))),
            "frac_corr_better_than_low": float(np.mean(e1 < e0)),
            "frac_low_improves": float(np.mean(e0 < eb)),
            "frac_corr_improves": float(np.mean(e1 < eb)),
        }

    gt_rho0 = np.asarray([r["gt_rho0"] for r in gt_stats])
    gt_rho1 = np.asarray([r["gt_rho1"] for r in gt_stats])
    gt_n0 = np.asarray([r["gt_norm0"] for r in gt_stats])
    gt_n1 = np.asarray([r["gt_norm1"] for r in gt_stats])
    summary["at_gt"] = {
        "mean_rho0": float(gt_rho0.mean()),
        "mean_rho1": float(gt_rho1.mean()),
        "mean_norm0": float(gt_n0.mean()),
        "mean_norm1": float(gt_n1.mean()),
        "median_ratio_norm": float(np.median(
            gt_n1 / np.maximum(gt_n0, 1e-12))),
    }

    with open(os.path.join(args.out, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'frac':>7}  {'views':>6}  {'rho0':>7}  {'rho1':>7}  "
          f"{'cos':>7}  {'err0/before':>11}  {'err1/before':>11}  "
          f"{'corr<low':>8}")
    for frac, s in summary["by_frac"].items():
        print(f"{frac:>7}  {s['views']:>6}  {s['mean_rho0']:>7.4f}  "
              f"{s['mean_rho1']:>7.4f}  {s['mean_cos']:>7.4f}  "
              f"{s['mean_ratio_low']:>11.4f}  {s['mean_ratio_corr']:>11.4f}  "
              f"{s['frac_corr_better_than_low']:>8.3f}")
    print(f"at GT: mean rho {summary['at_gt']['mean_rho0']:.4f} -> "
          f"{summary['at_gt']['mean_rho1']:.4f}; "
          f"median grad norm ratio {summary['at_gt']['median_ratio_norm']:.4f}")
    if any(skipped.values()):
        print(f"skipped views: {skipped} (of {views_seen})")
    if fd_results:
        print(f"finite-diff check: max rel err "
              f"{max(r['rel_err'] for r in fd_results):.3e}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
