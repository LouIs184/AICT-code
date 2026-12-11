#!/usr/bin/env python3
"""Pre-iteration check of the frozen PnP denoiser (GPT doc 25 §2).

Two input sources, matching the two checks in doc 25:

* ``--input noisy``: clean GT + Gaussian noise at several strengths
  (``sigma = m * sigma_hat``), with the same ``eps`` for every strength so the
  rows are paired.  Verifies the denoiser on the noise model it was trained on
  and the identity behaviour at ``m=0``.
* ``--input step``: run one physical data step (GN / plain / mid band) from the
  frozen B output and denoise the result.  Gaussian noise is only a stand-in
  prior; this check shows what the denoiser does to the **structured** error
  the real data step produces (does it keep edges, does the flat residual
  actually drop?).

Metrics (normalized domain, per view then averaged): L1, RMSE, PSNR, edge
RMSE (top-10% GT gradient pixels) and flat-region high-pass RMS.

Example::

    python scripts/eval_denoiser.py \
      --denoiser-checkpoint runs/Denoiser_varNF/checkpoints/best.dat \
      --input noisy --list varNF_list/valid_varNF_views.txt \
      --heads-json Options/varNF_heads.json --out runs/denoiser_valid_noisy

    python scripts/eval_denoiser.py \
      --denoiser-checkpoint runs/Denoiser_varNF/checkpoints/best.dat \
      --input step --recovery-config experiments/unet_varNF_residual.yaml \
      --recovery-checkpoint runs/UNet_varNF_Residual/checkpoints/model_at_epoch_040.dat \
      --list varNF_list/valid_varNF_views.txt --heads-json Options/varNF_heads.json \
      --data-step gn --out runs/denoiser_valid_step
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diag_iterative_targets import PairDataset
from pnp_common import (absorption_metrics, build_denoiser,
                        build_observation, load_recovery, make_band_masks,
                        recovery_forward)
from run_pnp import _data_step
from src.config import (ObservationConfig, PnPIterationConfig, load_config,
                        load_pnp_config)
from src.data.denoise_reader import DenoiseReader


def _sigma_values(args, sigma_hat):
    """Return ``[(absolute_sigma, multiplier_of_sigma_hat), ...]``.

    ``--sigma`` is an **absolute** strength in normalized units; ``--sigmas``
    is a list of multipliers of ``sigma_hat``.  Keeping both lets the report
    say which strength was actually used.
    """
    if args.sigma:
        vals = [float(v) for v in args.sigma.split(",") if v.strip()]
        return [(v, v / max(sigma_hat, 1e-12)) for v in vals]
    mult = [float(v) for v in args.sigmas.split(",") if v.strip()]
    return [(m * sigma_hat, m) for m in mult]


def _accumulate(rows, head, view, sigma, sigma_rel, tag, pred, gt, flat_pct,
                extra=None):
    m = absorption_metrics(pred, gt, flat_pct)
    rec = {"head": head, "view": view, "sigma": float(sigma),
           "sigma_rel": float(sigma_rel), "stage": tag}
    for k, t in m.items():
        rec[k] = float(t[0].item())
    if extra:
        rec.update(extra)
    rows.append(rec)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--denoiser-checkpoint", required=True)
    ap.add_argument("--input", choices=["noisy", "step"], default="noisy")
    ap.add_argument("--list", required=True)
    ap.add_argument("--heads-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pnp-config", default=None,
                    help="Reuse experiments/pnp_varNF.yaml observation and "
                         "data-step settings (recommended for --input step)")
    ap.add_argument("--recovery-config", default=None)
    ap.add_argument("--recovery-checkpoint", default=None)
    ap.add_argument("--data-step", choices=["gn", "plain", "mid"],
                    default=None)
    ap.add_argument("--mid-step", type=float, default=None)
    ap.add_argument("--damping-rel", type=float, default=None)
    ap.add_argument("--cg-iters", type=int, default=None)
    ap.add_argument("--no-line-search", action="store_true")
    ap.add_argument("--fixed-step", type=float, default=None)
    ap.add_argument("--y-file", default=None,
                    help="Propagation target; defaults to the PnP config or "
                         "proj_pbi_fs_dec_blur.raw")
    ap.add_argument("--mtf-h", default="./assets/mtf/mtf_h_mps.mat")
    ap.add_argument("--mtf-v", default="./assets/mtf/mtf_v_mps.mat")
    ap.add_argument("--focal-ratio", type=float, default=0.01)
    ap.add_argument("--pad", type=int, default=8)
    ap.add_argument("--sigmas", default="0,0.5,1.0,2.0",
                    help="Multipliers of sigma_hat (noisy mode)")
    ap.add_argument("--sigma", default=None,
                    help="Absolute sigma values (comma separated); overrides "
                         "--sigmas")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--flat-percentile", type=float, default=30.0)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, ckpt = build_denoiser(args.denoiser_checkpoint, device)
    sigma_hat = float(ckpt["sigma_hat"])
    sigma_pairs = _sigma_values(args, sigma_hat)
    print(f"denoiser: {args.denoiser_checkpoint}")
    print(f"sigma_hat {sigma_hat:.6e}")
    print("test strengths (absolute, x sigma_hat): "
          + ", ".join(f"{a:.6e} ({r:.3f}x)" for a, r in sigma_pairs))

    rows = []
    if args.input == "noisy":
        clip = float(ckpt.get("clip_max", 0.16))
        cr, cc = int(ckpt.get("crop_rows", 122)), int(ckpt.get("crop_cols", 2))
        vs = tuple(ckpt.get("view_shape", [500, 500]))
        ds = DenoiseReader(args.list, clip_max=clip, crop_rows=cr,
                           crop_cols=cc, view_shape=vs)
        if args.limit:
            ds.rows = ds.rows[:args.limit]
            ds.n = len(ds.rows)
            ds.heads = ds.heads[:args.limit]
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        gen = torch.Generator(device=device)
        gen.manual_seed(int(args.seed))
        seen = 0
        for batch in loader:
            clean = batch["clean"].to(device, non_blocking=True)
            heads = batch["head"]
            views = batch["view"]
            if isinstance(heads, str):
                heads = [heads]
            eps = torch.randn(clean.shape, generator=gen, device=device,
                              dtype=clean.dtype)
            for sigma_abs, rel in sigma_pairs:
                sigt = torch.full((clean.size(0),), sigma_abs,
                                  device=device, dtype=clean.dtype)
                v = clean + sigt.view(-1, 1, 1, 1) * eps
                with torch.no_grad():
                    out = model(v, sigt)
                for j in range(clean.size(0)):
                    _accumulate(rows, heads[j], int(views[j]), sigma_abs,
                                rel, "input", v[j:j + 1], clean[j:j + 1],
                                args.flat_percentile)
                    _accumulate(rows, heads[j], int(views[j]), sigma_abs,
                                rel, "output", out[j:j + 1], clean[j:j + 1],
                                args.flat_percentile)
            seen += clean.size(0)
            print(f"  {seen}/{len(ds)}", end="\r", flush=True)
        print()
    else:
        # The step input must match the actual PnP iteration.  Reuse the PnP
        # config (observation operator + data step incl. line search) rather
        # than re-deriving it from the B-group YAML, which has no
        # ``observation`` section.
        pcfg = load_pnp_config(args.pnp_config) if args.pnp_config else None
        pnp_iter = pcfg.pnp if pcfg else PnPIterationConfig()
        if args.data_step:
            pnp_iter.data_step = args.data_step
        if args.mid_step is not None:
            pnp_iter.mid_step = float(args.mid_step)
        if args.damping_rel is not None:
            pnp_iter.damping_rel = float(args.damping_rel)
        if args.cg_iters is not None:
            pnp_iter.cg_iters = int(args.cg_iters)
        if args.no_line_search:
            pnp_iter.use_line_search = False
        if args.fixed_step is not None:
            pnp_iter.fixed_step = float(args.fixed_step)

        rec_config = args.recovery_config or (
            pcfg.recovery.config if pcfg else None)
        rec_ckpt = args.recovery_checkpoint or (
            pcfg.recovery.checkpoint if pcfg else None)
        if not rec_config or not rec_ckpt:
            sys.exit("--input step needs --recovery-config/--checkpoint "
                     "(or --pnp-config)")
        cfg = load_config(rec_config)
        if pcfg:
            # Use the PnP data geometry so the step input is identical to
            # what the iteration will see.
            clip = float(pcfg.data.clip_max)
            crop_rows, crop_cols = pcfg.data.crop_rows, pcfg.data.crop_cols
            view_shape = tuple(pcfg.data.view_shape)
            y_file = args.y_file or pcfg.data.y_file
        else:
            clip = float(cfg.data.norm_clip_max)
            crop_rows, crop_cols = cfg.data.crop_rows, cfg.data.crop_cols
            view_shape = tuple(cfg.data.view_shape)
            y_file = args.y_file or "proj_pbi_fs_dec_blur.raw"
        ds = PairDataset(args.list, y_file, clip, crop_rows,
                         crop_cols, view_shape, args.heads_json)
        if args.limit:
            ds.rows = ds.rows[:args.limit]
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        rec, _ = load_recovery(rec_config, rec_ckpt, device)
        oc = pcfg.observation if pcfg else ObservationConfig()
        oc.mtf_h, oc.mtf_v = args.mtf_h, args.mtf_v
        oc.focal_ratio, oc.pad = args.focal_ratio, args.pad
        obs = build_observation(oc, clip, device)
        print(f"data step: {pnp_iter.data_step}, line search "
              f"{pnp_iter.use_line_search}, cg {pnp_iter.cg_iters}")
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
            views = batch["view"]
            if isinstance(heads, str):
                heads = [heads]
            x0 = recovery_forward(rec, s, cfg.model)
            if masks is None:
                masks = make_band_masks(pnp_iter, x0.shape[-2],
                                        x0.shape[-1], device)
            for j in range(x0.size(0)):
                xj, gtj, yj = x0[j:j + 1], gt[j:j + 1], y[j:j + 1]
                u, info = _data_step(obs, xj, yj, nf[j:j + 1], a[j:j + 1],
                                     mag[j:j + 1], pnp_iter, masks,
                                     args.seed + seen * 17 + 1)
                _accumulate(rows, heads[j], int(views[j]), 0.0, 0.0, "x0",
                            xj, gtj, args.flat_percentile)
                _accumulate(rows, heads[j], int(views[j]), 0.0, 0.0, "step",
                            u, gtj, args.flat_percentile,
                            extra={"s": info["s"],
                                   "zero_step": int(info["zero_step"]),
                                   "D_before": info["D_before"],
                                   "D_after": info["D_after"]})
                for sigma_abs, rel in sigma_pairs:
                    sigt = torch.full((1,), sigma_abs, device=device,
                                      dtype=u.dtype)
                    with torch.no_grad():
                        out = model(u, sigt)
                    _accumulate(rows, heads[j], int(views[j]), sigma_abs,
                                rel, "output", out, gtj,
                                args.flat_percentile)
                seen += 1
            print(f"  {seen}/{len(ds)}", end="\r", flush=True)
        print()

    if not rows:
        sys.exit("no rows evaluated")

    os.makedirs(args.out, exist_ok=True)
    # Rows have different optional fields (step rows carry ``s``/``D_*``),
    # so use the union of keys instead of the first row's keys.
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(args.out, "per_view.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def _mean(sub, key):
        return float(np.mean([r[key] for r in sub])) if sub else float("nan")

    summary = {"denoiser": os.path.abspath(args.denoiser_checkpoint),
               "input": args.input, "list": os.path.abspath(args.list),
               "sigma_hat": sigma_hat,
               "sigmas": [{"sigma": a, "sigma_rel": r}
                          for a, r in sigma_pairs],
               "views": len({(r["head"], r["view"]) for r in rows}),
               "by": {}}
    print(f"\n{'stage':>8} {'sigma':>12} {'x_sig':>7} {'head':>5} {'n':>5} "
          f"{'L1':>10} {'RMSE':>10} {'edge':>10} {'flat_hp':>10}")
    stages = sorted({r["stage"] for r in rows})
    for stage in stages:
        pairs = ([(0.0, 0.0)] if stage in ("x0", "step")
                 else sigma_pairs)
        for sigma_abs, rel in pairs:
            sub = [r for r in rows if r["stage"] == stage
                   and abs(r["sigma"] - sigma_abs) < 1e-15]
            for head in sorted({r["head"] for r in sub}) + ["all"]:
                ss = sub if head == "all" else [r for r in sub
                                                if r["head"] == head]
                if not ss:
                    continue
                d = {k: _mean(ss, k) for k in
                     ("l1", "rmse", "psnr", "edge", "flat_hp")}
                d["n"] = len(ss)
                d["sigma"] = sigma_abs
                d["sigma_rel"] = rel
                summary["by"].setdefault(
                    f"{stage}|sigma={sigma_abs:.6e}", {})[head] = d
                print(f"{stage:>8} {sigma_abs:>12.5e} {rel:>7.3f} "
                      f"{head:>5} {len(ss):>5} "
                      f"{d['l1']:>10.6f} {d['rmse']:>10.6f} "
                      f"{d['edge']:>10.6f} {d['flat_hp']:>10.6f}")

    # noisy mode: x0 row also uses sigma=0 -- report the sigma=0 identity
    # check explicitly when present.
    with open(os.path.join(args.out, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nsummary: {os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    main()
