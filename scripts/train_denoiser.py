#!/usr/bin/env python3
"""Train the frozen PnP denoiser on clean varNF absorption projections.

Training pairs are generated online (GPT doc 25 §2)::

    x_clean  = clip(gt, 0, clip_max) / clip_max
    v        = x_clean + sigma * eps,   eps ~ N(0, 1)
    loss     = L1(D(v, sigma), x_clean)

``sigma`` is sampled uniformly in ``[0, sigma_max * sigma_hat]`` with a
fraction ``zero_sigma_frac`` of clean (``sigma=0``) samples, so the network
learns both to denoise and to behave like the identity at zero strength.
``sigma_hat`` comes from ``scripts/calib_noise_sigma.py``.

Selection uses heads 17/18 (the recovery-model validation heads): the score
is the mean L1 at low strengths (0.5 and 1.0 sigma_hat) plus
``select_edge_weight`` times the mean edge RMSE there, so the chosen
checkpoint must denoise without eating edges.

Example::

    python scripts/calib_noise_sigma.py ... --out runs/Denoiser_varNF/sigma_calib.json
    python scripts/train_denoiser.py --config experiments/denoiser_varNF.yaml
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pnp_common import absorption_metrics
from src.config import load_denoise_config, save_config
from src.data.correction_reader import sha256_file
from src.data.denoise_reader import DenoiseReader
from src.models import SigmaDenoiser


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def _build_optimizer(model, cfg):
    name = cfg.optimizer.name
    kw = dict(lr=cfg.optimizer.lr, betas=tuple(cfg.optimizer.betas),
              eps=cfg.optimizer.eps,
              weight_decay=cfg.optimizer.weight_decay)
    if name == "Adam":
        return torch.optim.Adam(model.parameters(), **kw)
    if name == "AdamW":
        return torch.optim.AdamW(model.parameters(), **kw)
    raise ValueError(f"unsupported optimizer: {name}")


def _build_scheduler(opt, cfg):
    name = cfg.scheduler.name
    if name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg.scheduler.t_max)
    if name == "StepLR":
        return torch.optim.lr_scheduler.StepLR(
            opt, step_size=cfg.scheduler.step_size,
            gamma=cfg.scheduler.gamma)
    raise ValueError(f"unsupported scheduler: {name}")


def _read_sigma_hat(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"sigma calibration not found: {path}. Run "
            "scripts/calib_noise_sigma.py first.")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if "sigma_hat" not in d or float(d["sigma_hat"]) <= 0:
        raise ValueError(f"bad sigma calibration file: {path}")
    return float(d["sigma_hat"]), d


def _loaders(cfg, args):
    dc = cfg.data
    tr = DenoiseReader(dc.train_txt, clip_max=dc.clip_max,
                       crop_rows=dc.crop_rows, crop_cols=dc.crop_cols,
                       view_shape=tuple(dc.view_shape))
    va = DenoiseReader(dc.valid_txt, clip_max=dc.clip_max,
                       crop_rows=dc.crop_rows, crop_cols=dc.crop_cols,
                       view_shape=tuple(dc.view_shape))
    if args.limit:
        tr.rows = tr.rows[:args.limit]
        tr.n = len(tr.rows)
        tr.heads = tr.heads[:args.limit]
    if args.valid_limit:
        va.rows = va.rows[:args.valid_limit]
        va.n = len(va.rows)
        va.heads = va.heads[:args.valid_limit]
    gen = torch.Generator()
    gen.manual_seed(int(cfg.experiment.seed))
    tr_loader = DataLoader(tr, batch_size=args.batch_size or dc.batch_size,
                           shuffle=dc.shuffle, num_workers=dc.num_workers,
                           pin_memory=True, generator=gen,
                           worker_init_fn=_worker_init)
    va_loader = DataLoader(va, batch_size=args.valid_batch_size
                           or dc.valid_batch_size, shuffle=False,
                           num_workers=dc.num_workers, pin_memory=True,
                           worker_init_fn=_worker_init)
    return tr, va, tr_loader, va_loader


def _sample_sigma(b, lo, hi, zero_frac, gen, device, dtype,
                  mode="uniform"):
    """Draw strengths in ``[lo, hi]``; ``zero_frac`` set to 0.

    ``mode='log'`` samples log-uniformly, which covers both the tiny core
    scale (sigma_hat) and a several-times-larger tail in one run.
    """
    u = torch.rand(b, generator=gen, device=device, dtype=dtype)
    if mode == "log":
        lo = max(float(lo), 1e-12)
        ln = math.log(lo) + u * (math.log(float(hi)) - math.log(lo))
        sig = ln.exp()
    else:
        sig = float(lo) + u * (float(hi) - float(lo))
    z = torch.rand(b, generator=gen, device=device, dtype=dtype)
    return torch.where(z < float(zero_frac), torch.zeros_like(sig), sig)


def _random_patch(t, gen, size):
    h, w = t.shape[-2:]
    ph, pw = min(size, h), min(size, w)
    top = int(torch.randint(0, h - ph + 1, (1,), generator=gen).item())
    left = int(torch.randint(0, w - pw + 1, (1,), generator=gen).item())
    return t[..., top:top + ph, left:left + pw]


@torch.no_grad()
def evaluate(model, loader, device, sigmas, sigma_hat, seed, flat_percentile):
    """Paired noise across strengths; report input and output metrics.

    The same ``eps`` field is used for every sigma in a batch, so the rows
    for different strengths are comparable view by view.
    """
    model.eval()
    acc = {str(m): {"views": 0,
                    "input": {}, "output": {}}
           for m in sigmas}
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    for batch in loader:
        clean = batch["clean"].to(device, non_blocking=True)
        eps = torch.randn(clean.shape, generator=gen, device=device,
                          dtype=clean.dtype)
        for m in sigmas:
            sig = torch.full((clean.size(0),), float(m) * sigma_hat,
                             device=device, dtype=clean.dtype)
            v = clean + sig.view(-1, 1, 1, 1) * eps
            out = model(v, sig)
            mi = absorption_metrics(v, clean, flat_percentile)
            mo = absorption_metrics(out, clean, flat_percentile)
            st = acc[str(m)]
            st["views"] += clean.size(0)
            for key, val in (("input", mi), ("output", mo)):
                d = st[key]
                for name, t in val.items():
                    d[name] = d.get(name, 0.0) + float(t.mean().item()) \
                        * clean.size(0)
    for m, st in acc.items():
        n = max(st["views"], 1)
        for key in ("input", "output"):
            st[key] = {k: v / n for k, v in st[key].items()}
    model.train()
    return acc


def _select_score(valid, sigmas, edge_weight):
    if not valid:
        return float("inf"), float("inf"), float("inf"), []
    low = [m for m in sigmas if 0 < m <= 1.0 and str(m) in valid]
    if not low:
        low = [m for m in sigmas if m > 0 and str(m) in valid]
    if not low:
        return float("inf"), float("inf"), float("inf"), []
    l1 = float(np.mean([valid[str(m)]["output"]["l1"] for m in low]))
    edge = float(np.mean([valid[str(m)]["output"]["edge"] for m in low]))
    return l1 + float(edge_weight) * edge, l1, edge, low


def _save(path, model, opt, sched, cfg, epoch, valid, sigma_hat,
          sigma_calib, tr, va):
    torch.save({
        "state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "lr_scheduler": sched.state_dict(),
        "arch": {
            "kind": cfg.model.kind,
            "model_chl": int(cfg.model.model_chl),
            "zero_init_last": bool(cfg.model.zero_init_last),
        },
        "sigma_hat": float(sigma_hat),
        "sigma_hat_source": sigma_calib.get("recovery_checkpoint", ""),
        "sigma_min": float(cfg.data.sigma_min),
        "sigma_max": float(cfg.data.sigma_max),
        "sigma_sampling": str(cfg.data.sigma_sampling),
        "zero_sigma_frac": float(cfg.data.zero_sigma_frac),
        "valid_sigmas": [float(v) for v in cfg.data.valid_sigmas],
        "clip_max": float(cfg.data.clip_max),
        "crop_rows": int(cfg.data.crop_rows),
        "crop_cols": int(cfg.data.crop_cols),
        "view_shape": list(cfg.data.view_shape),
        "train_list": os.path.abspath(cfg.data.train_txt),
        "valid_list": os.path.abspath(cfg.data.valid_txt),
        "train_sha256": sha256_file(cfg.data.train_txt),
        "valid_sha256": sha256_file(cfg.data.valid_txt),
        "train_heads": sorted(set(tr.heads)),
        "valid_heads": sorted(set(va.heads)),
        "sigma_json": os.path.abspath(cfg.data.sigma_json),
        "epoch": int(epoch),
        "valid": valid,
    }, path)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--valid-limit", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--valid-batch-size", type=int, default=None)
    ap.add_argument("--patch-size", type=int, default=0,
                    help="Random-crop training patches (0 = full view)")
    ap.add_argument("--sigma-json", default=None)
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--select-edge-weight", type=float, default=0.5,
                    help="Weight of mean edge RMSE in the selection score")
    ap.add_argument("--resume", default=None,
                    help="Checkpoint path, or 'auto' for the latest "
                         "model_at_epoch_*.dat in the save directory")
    args = ap.parse_args()

    cfg = load_denoise_config(args.config)
    if args.save_dir:
        cfg.training.save_dir = args.save_dir
        cfg.training.log_dir = args.save_dir
    if args.sigma_json:
        cfg.data.sigma_json = args.sigma_json
    if args.epochs:
        cfg.training.epochs = int(args.epochs)

    sigma_hat, sigma_calib = _read_sigma_hat(cfg.data.sigma_json)
    sigma_lo = float(cfg.data.sigma_min) * sigma_hat
    sigma_hi = float(cfg.data.sigma_max) * sigma_hat
    sampling = str(cfg.data.sigma_sampling)
    if sampling not in ("uniform", "log"):
        raise ValueError(f"unknown sigma_sampling: {sampling}")
    sigmas = [float(v) for v in cfg.data.valid_sigmas]
    print(f"sigma_hat {sigma_hat:.6e} (normalized); train range "
          f"[{sigma_lo:.6e}, {sigma_hi:.6e}] ({sampling})")
    print(f"valid strengths (x sigma_hat): {sigmas}")

    _set_seed(int(cfg.experiment.seed))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tr, va, tr_loader, va_loader = _loaders(cfg, args)
    print(f"train {len(tr)} views, valid {len(va)} views "
          f"(clean targets = proj_no_pbi.raw)")

    model = SigmaDenoiser(model_chl=cfg.model.model_chl,
                          zero_init_last=cfg.model.zero_init_last).to(device)
    opt = _build_optimizer(model, cfg)
    sched = _build_scheduler(opt, cfg)

    save_dir = cfg.training.save_dir
    ckpt_dir = os.path.join(save_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=cfg.training.log_dir)
    save_config(cfg, os.path.join(save_dir, "config.yaml"))
    save_config(cfg, os.path.join(ckpt_dir, "config.yaml"))

    start_epoch = 0
    best_score = float("inf")
    best_epoch = -1
    if args.resume:
        if args.resume == "auto":
            from src.utils.io_utils import find_lastest_file
            try:
                path = find_lastest_file(ckpt_dir)
            except FileNotFoundError:
                path = os.path.join(ckpt_dir, "best.dat")
        else:
            path = args.resume
        if not os.path.isfile(path):
            raise FileNotFoundError(f"resume checkpoint not found: {path}")
        ck = torch.load(path, map_location="cpu")
        model.load_state_dict(ck["state_dict"])
        if ck.get("optimizer_state_dict"):
            opt.load_state_dict(ck["optimizer_state_dict"])
        if ck.get("lr_scheduler"):
            sched.load_state_dict(ck["lr_scheduler"])
        if abs(float(ck.get("sigma_hat", -1)) - sigma_hat) > 1e-12:
            raise ValueError(
                f"resume sigma_hat={ck.get('sigma_hat')} != calibration "
                f"{sigma_hat}; regenerate noise pairs or restore the "
                "original calibration file")
        old_sig = ck.get("valid_sigmas")
        if old_sig is not None and [float(v) for v in old_sig] != sigmas:
            raise ValueError(
                f"resume valid_sigmas={old_sig} != config {sigmas}")
        for key, want in (("sigma_max", float(cfg.data.sigma_max)),
                          ("sigma_min", float(cfg.data.sigma_min)),
                          ("sigma_sampling", sampling)):
            got = ck.get(key)
            if got is not None and str(got) != str(want):
                raise ValueError(
                    f"resume {key}={got!r} != config {want!r}")
        start_epoch = int(ck.get("epoch", 0))
        best_epoch = start_epoch
        score, _, _, _ = _select_score(ck.get("valid", {}), sigmas,
                                       args.select_edge_weight)
        best_score = min(best_score, score)
        print(f"resumed {path} at epoch {start_epoch}; "
              f"select score {best_score:.6f}")
    if start_epoch >= int(cfg.training.epochs):
        print(f"checkpoint already at epoch {start_epoch} >= "
              f"{cfg.training.epochs}; nothing to do")
        writer.close()
        return

    gen = torch.Generator(device=device)
    gen.manual_seed(int(cfg.experiment.seed) + 101)
    for epoch in range(start_epoch, int(cfg.training.epochs)):
        model.train()
        run_l1 = 0.0
        run_n = 0
        run_sigma = 0.0
        pbar = tqdm(tr_loader, desc=f"Train E{epoch + 1}/{cfg.training.epochs}")
        for bi, batch in enumerate(pbar):
            clean = batch["clean"].to(device, non_blocking=True)
            if args.patch_size and args.patch_size > 0:
                clean = _random_patch(clean, gen, int(args.patch_size))
            b = clean.size(0)
            sig = _sample_sigma(b, sigma_lo, sigma_hi,
                                cfg.data.zero_sigma_frac, gen, device,
                                clean.dtype, sampling)
            eps = torch.randn(clean.shape, generator=gen, device=device,
                              dtype=clean.dtype)
            v = clean + sig.view(-1, 1, 1, 1) * eps
            out = model(v, sig)
            loss = F.l1_loss(out, clean)
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_l1 += float(loss.item()) * b
            run_n += b
            run_sigma += float(sig.mean().item()) * b
            if bi % max(int(cfg.training.log_interval), 1) == 0:
                pbar.set_postfix({
                    "l1": f"{run_l1 / max(run_n, 1):.6f}",
                    "sigma": f"{run_sigma / max(run_n, 1):.3e}",
                    "lr": f"{opt.param_groups[0]['lr']:.2e}",
                })
        sched.step()
        train_l1 = run_l1 / max(run_n, 1)
        valid = evaluate(model, va_loader, device, sigmas, sigma_hat,
                         int(cfg.experiment.seed) + 7,
                         float(cfg.data.flat_percentile))
        score, sel_l1, sel_edge, low = _select_score(
            valid, sigmas, args.select_edge_weight)

        writer.add_scalar("train/l1", train_l1, epoch + 1)
        writer.add_scalar("train/sigma_mean", run_sigma / max(run_n, 1),
                          epoch + 1)
        for m in sigmas:
            writer.add_scalar(f"valid/{m}x/l1_in",
                              valid[str(m)]["input"]["l1"], epoch + 1)
            writer.add_scalar(f"valid/{m}x/l1_out",
                              valid[str(m)]["output"]["l1"], epoch + 1)
            writer.add_scalar(f"valid/{m}x/edge_in",
                              valid[str(m)]["input"]["edge"], epoch + 1)
            writer.add_scalar(f"valid/{m}x/edge_out",
                              valid[str(m)]["output"]["edge"], epoch + 1)
            writer.add_scalar(f"valid/{m}x/flat_hp_out",
                              valid[str(m)]["output"]["flat_hp"], epoch + 1)
        writer.add_scalar("valid/select_score", score, epoch + 1)
        print(f"E{epoch + 1}: train L1 {train_l1:.6f} | select {score:.6f} "
              f"(low strengths {low}: L1 {sel_l1:.6f} edge {sel_edge:.6f})")
        for m in sigmas:
            vi = valid[str(m)]["input"]
            vo = valid[str(m)]["output"]
            print(f"  {m:>4}x  in L1 {vi['l1']:.6f} edge {vi['edge']:.6f} "
                  f"| out L1 {vo['l1']:.6f} edge {vo['edge']:.6f} "
                  f"flat {vo['flat_hp']:.6f}")

        if (epoch + 1) % max(int(cfg.training.save_interval), 1) == 0:
            _save(os.path.join(ckpt_dir,
                               f"model_at_epoch_{epoch + 1:03d}.dat"),
                  model, opt, sched, cfg, epoch + 1, valid, sigma_hat,
                  sigma_calib, tr, va)
        if score < best_score:
            best_score = score
            best_epoch = epoch + 1
            _save(os.path.join(ckpt_dir, "best.dat"), model, opt, sched, cfg,
                  epoch + 1, valid, sigma_hat, sigma_calib, tr, va)
            print(f"  new best select score {best_score:.6f} "
                  f"(epoch {best_epoch})")

    writer.close()
    print(f"done; best select score {best_score:.6f} at epoch {best_epoch}")
    print(f"checkpoints: {ckpt_dir}")


if __name__ == "__main__":
    main()
