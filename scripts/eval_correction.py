#!/usr/bin/env python3
"""Evaluate a trained operator-correction network (doc 19).

Reports, per head:

* ``E0 = RMS(p_low - p_ref)`` and ``E1 = RMS(p_corr - p_ref)``;
* ``E1/E0`` and ``rho = E / RMS(p_ref - x)``;
* high-pass error ratio (does the correction improve fringes or just background?).

Example::

    python scripts/eval_correction.py \
      --checkpoint runs/Corrector_varNF_unet3/checkpoints/best.dat \
      --list varNF_list/valid_varNF_views.txt \
      --cache cache/varNF_correction/valid \
      --out runs/corrector_eval
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.correction_reader import CorrectionReader
from src.models.operator_correction import rms


def _highpass(x, sigma=3.0):
    """Separable Gaussian high-pass for a (B,1,H,W) tensor."""
    radius = max(1, int(3 * sigma))
    xs = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-(xs ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    y = F.conv2d(x, k.view(1, 1, -1, 1), padding=(radius, 0))
    y = F.conv2d(y, k.view(1, 1, 1, -1), padding=(0, radius))
    return x - y


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--heads-json", default=None,
                    help="Override the heads table stored in the checkpoint")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--nf-override", type=float, default=None,
                    help="Replace every sample's Fresnel number (NF-shuffle "
                         "diagnostic)")
    ap.add_argument("--save-examples", type=int, default=0,
                    help="Save this many per-head examples as .npz")
    ap.add_argument("--export-dir", default=None,
                    help="Also save input/gt/p_low/p_ref/p_corr raw volumes "
                         "in physical units (n_views, H, W), float32")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    arch = ckpt.get("arch")
    if not isinstance(arch, dict):
        sys.exit(f"{args.checkpoint} has no arch metadata")

    ds = CorrectionReader(
        list_txt=args.list,
        cache_dir=args.cache,
        ref_file=ckpt.get("ref_file", "proj_pbi.raw"),
        norm_clip_max=float(ckpt["clip_max"]),
        crop_rows=int(ckpt["crop_rows"]),
        crop_cols=int(ckpt["crop_cols"]),
        pad=int(ckpt.get("pad", 8)),
        view_shape=tuple(ckpt["view_shape"]),
        heads_json=args.heads_json or ckpt.get("heads_json", ""),
        with_input=bool(args.export_dir),
    )
    if args.limit:
        ds.rows = ds.rows[: args.limit]
        ds.heads = ds.heads[: args.limit]

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    export = None
    if args.export_dir:
        os.makedirs(args.export_dir, exist_ok=True)
        counts = {}
        for head in ds.heads:
            counts[head] = counts.get(head, 0) + 1
        h, w = ds.p_low.shape[1:]
        export = {"counts": counts, "pos": {head: 0 for head in counts},
                  "mm": {}}
        for head, n in counts.items():
            d = os.path.join(args.export_dir, head, "dose_1e8")
            os.makedirs(d, exist_ok=True)
            for name in ("input", "gt", "p_low", "p_ref", "p_corr"):
                path = os.path.join(d, f"{name}.raw")
                export["mm"][(head, name)] = np.memmap(
                    path, dtype="<f4", mode="w+", shape=(n, h, w))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    from src.models.operator_correction import build_corrector
    model = build_corrector(**arch)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()

    os.makedirs(args.out, exist_ok=True)
    ex_dir = os.path.join(args.out, "examples")
    if args.save_examples > 0:
        os.makedirs(ex_dir, exist_ok=True)
    saved = {}

    stats = {}
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        p_low = batch["p_low"].to(device, non_blocking=True)
        p_ref = batch["p_ref"].to(device, non_blocking=True)
        nf = batch["nf"].to(device, non_blocking=True)
        if args.nf_override is not None:
            nf = torch.full_like(nf, float(args.nf_override))
        heads = batch["head"]
        if isinstance(heads, str):
            heads = [heads]

        with torch.no_grad():
            p_corr, r_pred = model(x, p_low, nf)

        if export is not None:
            scale = float(ds.norm_clip_max)
            tensors = {"gt": x, "p_low": p_low, "p_ref": p_ref,
                       "p_corr": p_corr}
            if "input" in batch:
                tensors["input"] = batch["input"].to(device)
            for j, head in enumerate(heads):
                idx = export["pos"][head]
                for name, t in tensors.items():
                    export["mm"][(head, name)][idx] = (
                        t[j, 0] * scale).detach().cpu().numpy().astype("<f4")
                export["pos"][head] = idx + 1

        e0_img = p_low - p_ref
        e1_img = p_corr - p_ref
        e0 = rms(e0_img)
        e1 = rms(e1_img)
        sig = rms(p_ref - x)
        hp0 = rms(_highpass(e0_img))
        hp1 = rms(_highpass(e1_img))
        rp = rms(r_pred)
        rt = rms(p_ref - p_low)

        for j, head in enumerate(heads):
            s = stats.setdefault(head, {
                "views": 0, "e0_sq": 0.0, "e1_sq": 0.0, "sig_sq": 0.0,
                "hp0_sq": 0.0, "hp1_sq": 0.0, "rp_sq": 0.0, "rt_sq": 0.0,
            })
            s["views"] += 1
            s["e0_sq"] += float(e0[j].pow(2).item())
            s["e1_sq"] += float(e1[j].pow(2).item())
            s["sig_sq"] += float(sig[j].pow(2).item())
            s["hp0_sq"] += float(hp0[j].pow(2).item())
            s["hp1_sq"] += float(hp1[j].pow(2).item())
            s["rp_sq"] += float(rp[j].pow(2).item())
            s["rt_sq"] += float(rt[j].pow(2).item())

            n_saved = saved.get(head, 0)
            if args.save_examples > 0 and n_saved < args.save_examples:
                np.savez_compressed(
                    os.path.join(ex_dir, f"head{head}_sample{n_saved:03d}.npz"),
                    x=x[j, 0].cpu().numpy(),
                    p_low=p_low[j, 0].cpu().numpy(),
                    p_ref=p_ref[j, 0].cpu().numpy(),
                    p_corr=p_corr[j, 0].cpu().numpy(),
                    r_pred=r_pred[j, 0].cpu().numpy(),
                    e0=e0_img[j, 0].cpu().numpy(),
                    e1=e1_img[j, 0].cpu().numpy(),
                    nf=np.asarray(float(nf[j])),
                )
                saved[head] = saved.get(head, 0) + 1

    rows = []
    for head in sorted(stats):
        s = stats[head]
        n = max(s["views"], 1)
        e0 = math.sqrt(s["e0_sq"] / n)
        e1 = math.sqrt(s["e1_sq"] / n)
        sig = math.sqrt(s["sig_sq"] / n)
        hp0 = math.sqrt(s["hp0_sq"] / n)
        hp1 = math.sqrt(s["hp1_sq"] / n)
        rows.append({
            "head": head,
            "views": s["views"],
            "e0": e0,
            "e1": e1,
            "ratio": e1 / max(e0, 1e-12),
            "rho0": e0 / max(sig, 1e-12),
            "rho1": e1 / max(sig, 1e-12),
            "hp0": hp0,
            "hp1": hp1,
            "hp_ratio": hp1 / max(hp0, 1e-12),
            "r_pred_rms": math.sqrt(s["rp_sq"] / n),
            "r_tgt_rms": math.sqrt(s["rt_sq"] / n),
        })

    mean_ratio = float(np.mean([r["ratio"] for r in rows])) if rows else float("inf")
    worst = max(rows, key=lambda r: r["ratio"]) if rows else None

    csv_path = os.path.join(args.out, "metrics_by_head.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("head,views,e0,e1,ratio,rho0,rho1,hp0,hp1,hp_ratio,"
                "r_pred_rms,r_tgt_rms\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in (
                "head", "views", "e0", "e1", "ratio", "rho0", "rho1",
                "hp0", "hp1", "hp_ratio", "r_pred_rms", "r_tgt_rms")) + "\n")

    print(f"checkpoint: {args.checkpoint}")
    print(f"list      : {args.list}  ({len(ds)} views)")
    print(f"{'head':>4}  {'views':>5}  {'E0':>10}  {'E1':>10}  {'E1/E0':>7}  "
          f"{'rho0':>7}  {'rho1':>7}  {'hp ratio':>8}")
    for r in rows:
        print(f"{r['head']:>4}  {r['views']:>5}  {r['e0']:>10.4e}  "
              f"{r['e1']:>10.4e}  {r['ratio']:>7.4f}  {r['rho0']:>7.4f}  "
              f"{r['rho1']:>7.4f}  {r['hp_ratio']:>8.4f}")
    print(f"\nmean E1/E0: {mean_ratio:.4f}")
    if worst is not None:
        print(f"worst head: {worst['head']}  E1/E0 {worst['ratio']:.4f}  "
              f"rho1 {worst['rho1']:.4f}")
    print(f"CSV: {csv_path}")

    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "checkpoint": os.path.abspath(args.checkpoint),
            "list": os.path.abspath(args.list),
            "views": len(ds),
            "nf_override": args.nf_override,
            "mean_ratio": mean_ratio,
            "worst_head": worst["head"] if worst else None,
            "worst_ratio": worst["ratio"] if worst else None,
            "by_head": rows,
        }, indent=2, ensure_ascii=False))

    if export is not None:
        for mm in export["mm"].values():
            mm.flush()
        bad = {h: (export["pos"][h], n) for h, n in export["counts"].items()
               if export["pos"][h] != n}
        if bad:
            raise RuntimeError(f"exported view count mismatch: {bad}")
        meta = {
            "checkpoint": os.path.abspath(args.checkpoint),
            "list": os.path.abspath(args.list),
            "views": export["counts"],
            "shape": [int(v) for v in ds.p_low.shape[1:]],
            "dtype": "float32",
            "byte_order": "little-endian",
            "order": "row-major; physical units = normalized * clip_max",
            "norm_clip_max": float(ds.norm_clip_max),
            "crop_rows": int(ds.crop_rows),
            "crop_cols": int(ds.crop_cols),
            "view_shape": list(ds.view_shape),
            "ref_file": ds.ref_file,
            "nf_override": args.nf_override,
            "head_nf": ds.meta.get("head_nf", {}),
            "files": ["input", "gt", "p_low", "p_ref", "p_corr"],
        }
        with open(os.path.join(args.export_dir, "meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(f"raw export: {args.export_dir}")


if __name__ == "__main__":
    main()
