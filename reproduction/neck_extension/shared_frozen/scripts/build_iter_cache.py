#!/usr/bin/env python3
"""Build the iterative-unrolling cache (doc 23).

For every view in a split this script stores::

    x0 = B(s)
    g0 = grad_x 0.5*mean((F_NF(x0)-y)^2)
    s, y, gt

where ``s`` is the 3rd image, ``y`` is the 4th image and ``gt`` is
``proj_no_pbi.raw``.  The gradient RMS and log-NF statistics are computed on
the train split only and copied into the valid/test caches.

Example::

    python scripts/build_iter_cache.py \
      --config experiments/iterative_varNF_onestep.yaml \
      --split train --out cache/varNF_iterative/train --overwrite
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config, load_iterative_config
from src.data import proj_reader
from src.data.correction_reader import sha256_file
from src.models import (UNet2d, UNet2dDeepSuperviser, DenseUNet2d,
                        FocalSpotMTF, MeasuredPhysics, data_term)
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


def _list_for_split(cfg, split):
    if split == "train":
        return cfg.data.train_txt
    if split == "valid":
        return cfg.data.valid_txt
    return cfg.data.test_txt


def _crop_shape(view_shape, crop_rows, crop_cols):
    h = view_shape[0] - 2 * crop_rows if crop_rows > 0 else view_shape[0]
    w = view_shape[1] - 2 * crop_cols if crop_cols > 0 else view_shape[1]
    return int(h), int(w)


def _build_obs(cfg, device):
    oc = cfg.observation
    fs = None
    if oc.use_focal_spot:
        if not os.path.isfile(oc.mtf_h) or not os.path.isfile(oc.mtf_v):
            raise FileNotFoundError(
                f"MTF files not found: {oc.mtf_h}, {oc.mtf_v}")
        fs = FocalSpotMTF(oc.mtf_h, oc.mtf_v, ratio=oc.focal_ratio).to(device)
        fs = fs.double()
    return MeasuredPhysics(float(cfg.data.clip_max), int(oc.pad),
                           focal_spot=fs).to(device).eval()


def _load_stats(path):
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    for k in ("grad_rms", "nf_log_mean", "nf_log_std"):
        if k not in m:
            raise KeyError(f"{path} missing {k}")
    return m


def _band_mask(h, w, band, f_lo=1.0 / 32.0, f_hi=1.0 / 8.0,
               tau=0.005, device="cuda"):
    """Smooth low/mid/high/full radial masks (doc 23 §19)."""
    if band == "full":
        return None
    fy = torch.fft.fftfreq(h, d=1.0, device=device)
    fx = torch.fft.fftfreq(w, d=1.0, device=device)
    rho = (fy[:, None].pow(2) + fx[None, :].pow(2)).sqrt()
    lo = torch.sigmoid((f_lo - rho) / tau)
    hi = torch.sigmoid((rho - f_hi) / tau)
    if band == "low":
        return lo
    if band == "high":
        return hi
    if band == "mid":
        return (1.0 - lo - hi).clamp_min(0.0)
    raise ValueError(f"unknown band: {band}")


def _filter_residual(r, mask):
    f = torch.fft.fft2(r[:, 0])
    out = torch.fft.ifft2(f * mask[None]).real
    return out[:, None]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", choices=["train", "valid", "zero_shot_19_20"],
                    required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats-from", default="",
                    help="Train cache meta.json to copy grad_rms / log-NF stats "
                         "(required for valid/test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verify", type=int, default=0,
                    help="Recompute this many random views after writing")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--band", choices=["full", "low", "mid", "high"],
                    default="full",
                    help="Which residual band to backprop for g0")
    ap.add_argument("--f-lo", type=float, default=1.0 / 32.0)
    ap.add_argument("--f-hi", type=float, default=1.0 / 8.0)
    ap.add_argument("--tau", type=float, default=0.005)
    args = ap.parse_args()

    cfg = load_iterative_config(args.config)
    dc = cfg.data
    view_shape = tuple(int(v) for v in dc.view_shape)
    crop_h, crop_w = _crop_shape(view_shape, int(dc.crop_rows),
                                 int(dc.crop_cols))
    list_txt = _list_for_split(cfg, args.split)
    if not os.path.isfile(list_txt):
        sys.exit(f"list not found: {list_txt}")
    if os.path.isdir(args.out) and os.listdir(args.out) and not args.overwrite:
        sys.exit(f"{args.out} is not empty; pass --overwrite")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Recovery model
    rcfg = load_config(cfg.recovery.config)
    rmc = rcfg.model
    model = _build_model(rmc)
    ckpt = torch.load(cfg.recovery.checkpoint, map_location="cpu")
    model = load_model(model, ckpt).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    obs = _build_obs(cfg, device)

    ds = proj_reader(
        paired_img_txt=list_txt,
        norm_clip_max=float(dc.clip_max),
        crop_rows=int(dc.crop_rows),
        crop_cols=int(dc.crop_cols),
        view_shape=view_shape,
        phys_file=dc.y_file,
        heads_json=dc.heads_json,
        clip_meas=False,
    )
    if args.limit:
        ds.paired_files = ds.paired_files[: args.limit]
    n = len(ds)
    if n == 0:
        sys.exit("empty list")
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    os.makedirs(args.out, exist_ok=True)

    def _mm(name):
        return np.lib.format.open_memmap(
            os.path.join(args.out, f"{name}.npy"), mode="w+",
            dtype=np.float32, shape=(n, crop_h, crop_w))

    x0_mm, g0_mm, s_mm, y_mm, gt_mm = (_mm(k) for k in
                                      ("x0", "g0", "s", "y", "gt"))
    band_mask = _band_mask(crop_h, crop_w, args.band, args.f_lo, args.f_hi,
                           args.tau, device=device)

    stats = {}
    n_seen = 0
    sum_g2 = 0.0
    sum_log_nf = 0.0
    sum_log_nf2 = 0.0

    for batch in loader:
        s = batch["ldct"].to(device, non_blocking=True)
        gt = batch["rdct"].to(device, non_blocking=True)
        y = batch["meas"].to(device, non_blocking=True)
        nf = batch["nf"].to(device, non_blocking=True).reshape(-1)
        a = batch["pixel_size"].to(device, non_blocking=True).reshape(-1)
        mag = batch["mag"].to(device, non_blocking=True).reshape(-1)
        heads = batch["head"]
        if isinstance(heads, str):
            heads = [heads]

        with torch.no_grad():
            x0 = _forward(model, s, rmc)

        xg = x0.detach().clone().requires_grad_(True)
        f0 = obs(xg, nf, a, mag)
        if band_mask is None:
            d = data_term(f0, y)
        else:
            rb = _filter_residual(f0 - y, band_mask)
            d = 0.5 * rb.pow(2).flatten(1).mean(1)
        g, = torch.autograd.grad(d.sum(), xg, create_graph=False)
        g = g.detach()

        b = s.size(0)
        if n_seen + b > n:
            b = n - n_seen
        x0_mm[n_seen:n_seen + b] = x0[:b, 0].cpu().numpy()
        g0_mm[n_seen:n_seen + b] = g[:b, 0].cpu().numpy()
        s_mm[n_seen:n_seen + b] = s[:b, 0].cpu().numpy()
        y_mm[n_seen:n_seen + b] = y[:b, 0].cpu().numpy()
        gt_mm[n_seen:n_seen + b] = gt[:b, 0].cpu().numpy()

        with torch.no_grad():
            rms_f = data_term(f0.detach(), y).mul(2.0).sqrt()
            rms_e = (y - x0).pow(2).flatten(1).mean(1).sqrt()
            l1 = (x0 - gt).abs().flatten(1).mean(1)
            g_rms = g.pow(2).flatten(1).mean(1).sqrt()
            for j in range(b):
                h = heads[j]
                st = stats.setdefault(h, {
                    "views": 0, "l1": 0.0, "rho0": 0.0, "rms_f": 0.0,
                    "g_rms": 0.0})
                st["views"] += 1
                st["l1"] += float(l1[j].item())
                st["rho0"] += float((rms_f[j] / rms_e[j].clamp_min(1e-8)).item())
                st["rms_f"] += float(rms_f[j].item())
                st["g_rms"] += float(g_rms[j].item())

        sum_g2 += float(g.pow(2).sum().item())
        ln = torch.log(nf[:b])
        sum_log_nf += float(ln.sum().item())
        sum_log_nf2 += float((ln ** 2).sum().item())
        n_seen += b
        print(f"  {n_seen}/{n}", end="\r", flush=True)

    print()
    for name, mm in (("x0", x0_mm), ("g0", g0_mm), ("s", s_mm),
                     ("y", y_mm), ("gt", gt_mm)):
        mm.flush()

    npix = max(n_seen * crop_h * crop_w, 1)
    grad_rms = float(np.sqrt(sum_g2 / npix))
    nf_mean = float(sum_log_nf / max(n_seen, 1))
    nf_var = max(float(sum_log_nf2 / max(n_seen, 1)) - nf_mean ** 2, 0.0)
    nf_std = float(np.sqrt(nf_var) + 1e-8)

    if args.split != "train":
        stats_from = args.stats_from or os.path.join(
            dc.cache_dir, "train", "meta.json")
        if not os.path.isfile(stats_from):
            sys.exit(f"need --stats-from (missing {stats_from})")
        tr = _load_stats(stats_from)
        grad_rms = float(tr["grad_rms"])
        nf_mean = float(tr["nf_log_mean"])
        nf_std = float(tr["nf_log_std"])
        print(f"copied train stats: grad_rms={grad_rms:.6e} "
              f"nf_log={nf_mean:.4f}±{nf_std:.4f}")

    head_nf = {}
    head_az = {}
    with open(dc.heads_json, encoding="utf-8") as f:
        raw_heads = json.load(f)
    # Use the same formula as proj_reader.
    from src.data.proj_reader import nf_from_az
    for h, az in raw_heads.items():
        k = str(h).zfill(2)
        head_az[k] = [float(az[0]), float(az[1])]
        head_nf[k] = float(nf_from_az(az[0], az[1]))

    obs_meta = {
        "use_focal_spot": bool(cfg.observation.use_focal_spot),
        "focal_ratio": float(cfg.observation.focal_ratio),
        "pad": int(cfg.observation.pad),
        "mtf_h_sha256": (sha256_file(cfg.observation.mtf_h)
                         if cfg.observation.use_focal_spot else ""),
        "mtf_v_sha256": (sha256_file(cfg.observation.mtf_v)
                         if cfg.observation.use_focal_spot else ""),
    }
    meta = {
        "split": args.split,
        "list": os.path.abspath(list_txt),
        "list_sha256": sha256_file(list_txt),
        "views": int(n_seen),
        "shape": [int(crop_h), int(crop_w)],
        "dtype": "float32",
        "clip_max": float(dc.clip_max),
        "crop_rows": int(dc.crop_rows),
        "crop_cols": int(dc.crop_cols),
        "view_shape": list(view_shape),
        "heads_json": os.path.abspath(dc.heads_json),
        "heads_json_sha256": sha256_file(dc.heads_json),
        "head_nf": head_nf,
        "head_az": head_az,
        "recovery_config": os.path.abspath(cfg.recovery.config),
        "recovery_checkpoint": os.path.abspath(cfg.recovery.checkpoint),
        "recovery_checkpoint_sha256": sha256_file(cfg.recovery.checkpoint),
        "observation": obs_meta,
        "grad_band": args.band,
        "grad_band_cutoffs": [float(args.f_lo), float(args.f_hi),
                              float(args.tau)],
        "grad_rms": grad_rms,
        "nf_log_mean": nf_mean,
        "nf_log_std": nf_std,
        "files": ["x0", "g0", "s", "y", "gt"],
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    with open(os.path.join(args.out, "baseline_by_head.csv"), "w",
              encoding="utf-8") as f:
        f.write("head,views,mean_L1_x0,mean_rho0,mean_rms_f,mean_g_rms\n")
        for h in sorted(stats):
            st = stats[h]
            f.write(f"{h},{st['views']},{st['l1'] / st['views']:.8e},"
                    f"{st['rho0'] / st['views']:.6f},"
                    f"{st['rms_f'] / st['views']:.6e},"
                    f"{st['g_rms'] / st['views']:.6e}\n")

    print(f"views: {n_seen}")
    print(f"grad_rms: {grad_rms:.6e}")
    print(f"log NF: {nf_mean:.4f} ± {nf_std:.4f}")
    print(f"meta: {os.path.join(args.out, 'meta.json')}")

    if args.verify > 0:
        import random
        rng = random.Random(0)
        idxs = rng.sample(range(n_seen), min(args.verify, n_seen))
        max_x0 = max_g = 0.0
        for i in idxs:
            item = ds[i]
            s_i = item["ldct"][None].to(device)
            y_i = item["meas"][None].to(device)
            nf_i = item["nf"][None].to(device)
            a_i = item["pixel_size"][None].to(device)
            mag_i = item["mag"][None].to(device)
            with torch.no_grad():
                x0_i = _forward(model, s_i, rmc)
            xg = x0_i.detach().clone().requires_grad_(True)
            f_i = obs(xg, nf_i, a_i, mag_i)
            if band_mask is None:
                d_i = data_term(f_i, y_i)
            else:
                rb = _filter_residual(f_i - y_i, band_mask)
                d_i = 0.5 * rb.pow(2).flatten(1).mean(1)
            g_i, = torch.autograd.grad(d_i.sum(), xg)
            max_x0 = max(max_x0, float((x0_i[0, 0] - torch.from_numpy(
                np.asarray(x0_mm[i])).to(device)).abs().max()))
            max_g = max(max_g, float((g_i[0, 0] - torch.from_numpy(
                np.asarray(g0_mm[i])).to(device)).abs().max()))
        print(f"verify {len(idxs)} views: max|x0 diff|={max_x0:.3e} "
              f"max|g0 diff|={max_g:.3e}")


if __name__ == "__main__":
    main()
