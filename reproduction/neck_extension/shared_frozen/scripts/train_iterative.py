#!/usr/bin/env python3
"""Train the one-step / three-step iterative refinement network (doc 23).

The frozen recovery U-Net is **not** loaded here: its output ``x0`` and the
observation gradient ``g0`` are read from the cache built by
``build_iter_cache.py``.  This script only trains the small CNN that maps
``(x_k, s, -g_k/sigma_g, log NF)`` to an additive absorption correction.

Example::

    python scripts/train_iterative.py \
      --config experiments/iterative_varNF_onestep.yaml

Two runs with the same seed and opposite ``model.grad_mode`` (``real`` vs
``zero``) form the controlled comparison.
"""
import argparse
import json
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

from src.config import load_iterative_config, save_config
from src.data.correction_reader import sha256_file
from src.data.iterative_reader import IterativeReader
from src.losses import SSIM
from src.models import FocalSpotMTF, MeasuredPhysics, IterativeCNN, run_unroll
from src.utils.io_utils import find_lastest_file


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


def _build_obs(cfg, device):
    oc = cfg.observation
    fs = None
    if oc.use_focal_spot:
        fs = FocalSpotMTF(oc.mtf_h, oc.mtf_v, ratio=oc.focal_ratio).to(device)
        fs = fs.double()
    return MeasuredPhysics(float(cfg.data.clip_max), int(oc.pad),
                           focal_spot=fs).to(device).eval()


def _build_optimizer(cnn, cfg):
    name = cfg.optimizer.name
    kw = dict(lr=cfg.optimizer.lr, betas=tuple(cfg.optimizer.betas),
              eps=cfg.optimizer.eps, weight_decay=cfg.optimizer.weight_decay)
    if name == "Adam":
        return torch.optim.Adam(cnn.parameters(), **kw)
    if name == "AdamW":
        return torch.optim.AdamW(cnn.parameters(), **kw)
    raise ValueError(f"unsupported optimizer: {name}")


def _build_scheduler(opt, cfg):
    name = cfg.scheduler.name
    if name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt,
                                                          T_max=cfg.scheduler.t_max)
    if name == "StepLR":
        return torch.optim.lr_scheduler.StepLR(
            opt, step_size=cfg.scheduler.step_size, gamma=cfg.scheduler.gamma)
    raise ValueError(f"unsupported scheduler: {name}")


def _loaders(cfg, args):
    dc = cfg.data
    tr = IterativeReader(
        dc.train_txt, os.path.join(dc.cache_dir, "train"),
        clip_max=dc.clip_max, crop_rows=dc.crop_rows,
        crop_cols=dc.crop_cols, view_shape=tuple(dc.view_shape),
        heads_json=dc.heads_json, grad_band=dc.grad_band)
    va = IterativeReader(
        dc.valid_txt, os.path.join(dc.cache_dir, "valid"),
        clip_max=dc.clip_max, crop_rows=dc.crop_rows,
        crop_cols=dc.crop_cols, view_shape=tuple(dc.view_shape),
        heads_json=dc.heads_json, grad_band=dc.grad_band)
    if args.limit:
        tr.rows = tr.rows[:args.limit]
        tr.n = len(tr.rows)
        tr.heads = tr.heads[:args.limit]
    if args.valid_limit:
        va.rows = va.rows[:args.valid_limit]
        va.n = len(va.rows)
        va.heads = va.heads[:args.valid_limit]
    for k in ("grad_rms", "nf_log_mean", "nf_log_std"):
        if abs(float(getattr(tr, k)) - float(getattr(va, k))) > 1e-9:
            raise ValueError(
                f"train/valid {k} mismatch: {getattr(tr, k)} vs "
                f"{getattr(va, k)} (rebuild valid cache from train stats)")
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


def _log_nf_feat(nf, mean, std):
    z = (torch.log(nf.clamp_min(1e-6)) - mean) / max(std, 1e-8)
    return z.view(-1, 1, 1, 1)


def _step_batch(cnn, obs, batch, device, grad_rms, grad_mode, steps,
                nf_mean, nf_std):
    x0 = batch["x0"].to(device, non_blocking=True)
    g0 = batch["g0"].to(device, non_blocking=True)
    s = batch["s"].to(device, non_blocking=True)
    y = batch["y"].to(device, non_blocking=True)
    gt = batch["gt"].to(device, non_blocking=True)
    nf = batch["nf"].to(device, non_blocking=True).reshape(-1)
    a = batch["pixel_size"].to(device, non_blocking=True).reshape(-1)
    mag = batch["mag"].to(device, non_blocking=True).reshape(-1)
    lf = _log_nf_feat(nf, nf_mean, nf_std)
    xs, gs = run_unroll(cnn, obs, x0, s, g0, nf, a, mag, y, lf,
                        grad_rms, steps=steps, grad_mode=grad_mode)
    return xs, gs, s, y, gt, nf, lf, a, mag


@torch.no_grad()
def _metrics(pred, gt):
    l1 = (pred - gt).abs().flatten(1).mean(1)
    mse = (pred - gt).pow(2).flatten(1).mean(1)
    psnr = -10.0 * torch.log10(mse + 1e-8)
    return l1, psnr


def _edge_mask(gt):
    gx = F.pad(gt[..., :, 1:] - gt[..., :, :-1], (0, 1))
    gy = F.pad(gt[..., 1:, :] - gt[..., :-1, :], (0, 0, 0, 1))
    mag = (gx.pow(2) + gy.pow(2)).sqrt()
    q = torch.quantile(mag.flatten(1), 0.9, dim=1).view(-1, 1, 1, 1)
    return mag >= q


def _edge_rmse(pred, gt):
    m = _edge_mask(gt).to(pred.dtype)
    d = (pred - gt).pow(2)
    return ((d * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1)).sqrt()


def evaluate(cnn, obs, loader, device, grad_rms, grad_mode, steps,
             nf_mean, nf_std):
    cnn.eval()
    criterion = SSIM(data_range=1.0).to(device)
    sums = {"views": 0, "l1": 0.0, "psnr": 0.0, "ssim": 0.0,
            "l1_init": 0.0, "l1_final": 0.0, "edge": 0.0, "edge_init": 0.0}
    per_step = [0.0] * (steps + 1)
    by_head = {}
    for batch in loader:
        # steps>1 needs autograd for g_k; steps==1 does not.
        if steps > 1:
            xs, gs, s, y, gt, nf, lf, a, mag = _step_batch(
                cnn, obs, batch, device, grad_rms, grad_mode, steps,
                nf_mean, nf_std)
            xs = [x.detach() for x in xs]
        else:
            x0 = batch["x0"].to(device, non_blocking=True)
            s = batch["s"].to(device, non_blocking=True)
            g0 = batch["g0"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            nf = batch["nf"].to(device, non_blocking=True).reshape(-1)
            lf = _log_nf_feat(nf, nf_mean, nf_std)
            with torch.no_grad():
                xs, gs = run_unroll(cnn, obs, x0, s, g0, nf, None, None,
                                    None, lf, grad_rms, steps=1,
                                    grad_mode=grad_mode)
        heads = batch["head"]
        if isinstance(heads, str):
            heads = [heads]
        pred = xs[-1]
        l1, psnr = _metrics(pred, gt)
        l1_0, _ = _metrics(xs[0], gt)
        edge = _edge_rmse(pred, gt)
        edge_0 = _edge_rmse(xs[0], gt)
        for k, xk in enumerate(xs):
            per_step[k] += float((xk - gt).abs().mean().item()) * pred.size(0)
        for j in range(pred.size(0)):
            ssim_j = criterion(pred[j:j + 1], gt[j:j + 1]).item()
            h = heads[j]
            st = by_head.setdefault(h, {"views": 0, "l1": 0.0, "psnr": 0.0,
                                        "ssim": 0.0, "edge": 0.0,
                                        "edge_init": 0.0})
            st["views"] += 1
            st["l1"] += float(l1[j].item())
            st["psnr"] += float(psnr[j].item())
            st["ssim"] += ssim_j
            st["edge"] += float(edge[j].item())
            st["edge_init"] += float(edge_0[j].item())
            sums["views"] += 1
            sums["l1"] += float(l1[j].item())
            sums["psnr"] += float(psnr[j].item())
            sums["ssim"] += ssim_j
            sums["edge"] += float(edge[j].item())
            sums["edge_init"] += float(edge_0[j].item())
            sums["l1_init"] += float(l1_0[j].item())
            sums["l1_final"] += float(l1[j].item())
    n = max(sums["views"], 1)
    out = {
        "views": sums["views"],
        "l1": sums["l1"] / n,
        "psnr": sums["psnr"] / n,
        "ssim": sums["ssim"] / n,
        "l1_init": sums["l1_init"] / n,
        "edge": sums["edge"] / n,
        "edge_init": sums["edge_init"] / n,
        "per_step_l1": [v / n for v in per_step],
        "by_head": {
            h: {"views": s["views"], "l1": s["l1"] / max(s["views"], 1),
                "psnr": s["psnr"] / max(s["views"], 1),
                "ssim": s["ssim"] / max(s["views"], 1),
                "edge": s["edge"] / max(s["views"], 1),
                "edge_init": s["edge_init"] / max(s["views"], 1)}
            for h, s in by_head.items()},
    }
    cnn.train()
    return out


def _save(path, cnn, opt, sched, cfg, epoch, valid, grad_rms, nf_mean, nf_std,
          tr, va):
    torch.save({
        "state_dict": cnn.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "lr_scheduler": sched.state_dict(),
        "arch": {
            "kind": cfg.model.kind,
            "in_chl": cfg.model.in_chl,
            "channels": cfg.model.channels,
            "zero_init_last": cfg.model.zero_init_last,
        },
        "grad_mode": cfg.model.grad_mode,
        "grad_band": cfg.data.grad_band,
        "steps": int(cfg.unroll.steps),
        "clip_max": float(cfg.data.clip_max),
        "pad": int(cfg.observation.pad),
        "crop_rows": int(cfg.data.crop_rows),
        "crop_cols": int(cfg.data.crop_cols),
        "view_shape": list(cfg.data.view_shape),
        "heads_json": os.path.abspath(cfg.data.heads_json),
        "heads_json_sha256": sha256_file(cfg.data.heads_json),
        "grad_rms": float(grad_rms),
        "nf_log_mean": float(nf_mean),
        "nf_log_std": float(nf_std),
        "train_list": os.path.abspath(cfg.data.train_txt),
        "valid_list": os.path.abspath(cfg.data.valid_txt),
        "train_cache_meta": os.path.join(os.path.abspath(cfg.data.cache_dir),
                                         "train", "meta.json"),
        "valid_cache_meta": os.path.join(os.path.abspath(cfg.data.cache_dir),
                                         "valid", "meta.json"),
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
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--grad-mode", choices=["real", "zero"], default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--edge-weight", type=float, default=0.0,
                    help="Extra L1 weight on top-10%% gradient pixels")
    ap.add_argument("--resume", default=None,
                    help="Checkpoint path, or 'auto' for the latest "
                         "model_at_epoch_*.dat in the save directory")
    args = ap.parse_args()

    cfg = load_iterative_config(args.config)
    if args.grad_mode:
        cfg.model.grad_mode = args.grad_mode
    if args.steps:
        cfg.unroll.steps = int(args.steps)
    if args.save_dir:
        cfg.training.save_dir = args.save_dir
        cfg.training.log_dir = args.save_dir
    if args.cache_dir:
        cfg.data.cache_dir = args.cache_dir
    if args.epochs:
        cfg.training.epochs = int(args.epochs)
    if cfg.optimizer.name == "AdamW" and cfg.optimizer.weight_decay == 0:
        # keep YAML explicit; nothing to do
        pass

    _set_seed(int(cfg.experiment.seed))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tr, va, tr_loader, va_loader = _loaders(cfg, args)
    grad_rms = tr.grad_rms
    nf_mean, nf_std = tr.nf_log_mean, tr.nf_log_std
    print(f"train {len(tr)} views, valid {len(va)} views")
    print(f"grad_rms {grad_rms:.6e}; log NF {nf_mean:.4f}±{nf_std:.4f}")

    obs = _build_obs(cfg, device)
    cnn = IterativeCNN(in_chl=cfg.model.in_chl, channels=cfg.model.channels,
                       zero_init_last=cfg.model.zero_init_last).to(device)
    opt = _build_optimizer(cnn, cfg)
    sched = _build_scheduler(opt, cfg)

    save_dir = cfg.training.save_dir
    ckpt_dir = os.path.join(save_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=cfg.training.log_dir)
    save_config(cfg, os.path.join(save_dir, "config.yaml"))
    save_config(cfg, os.path.join(ckpt_dir, "config.yaml"))

    steps = int(cfg.unroll.steps)
    grad_mode = cfg.model.grad_mode
    start_epoch = 0
    best_l1 = float("inf")
    best_epoch = -1
    if args.resume:
        if args.resume == "auto":
            try:
                path = find_lastest_file(ckpt_dir)
            except FileNotFoundError:
                path = os.path.join(ckpt_dir, "best.dat")
        else:
            path = args.resume
        if not os.path.isfile(path):
            raise FileNotFoundError(f"resume checkpoint not found: {path}")
        ck = torch.load(path, map_location="cpu")
        cnn.load_state_dict(ck["state_dict"])
        if ck.get("optimizer_state_dict"):
            opt.load_state_dict(ck["optimizer_state_dict"])
        if ck.get("lr_scheduler"):
            sched.load_state_dict(ck["lr_scheduler"])
        start_epoch = int(ck.get("epoch", 0))
        best_epoch = start_epoch
        best_l1 = float(ck.get("valid", {}).get("l1", float("inf")))
        for key, want in (("grad_mode", grad_mode),
                          ("steps", steps),
                          ("grad_band", cfg.data.grad_band)):
            got = ck.get(key)
            if got is not None and str(got) != str(want):
                raise ValueError(
                    f"resume {key}={got!r} != config {want!r}; "
                    f"do not mix different experiment settings")
        print(f"resumed {path} at epoch {start_epoch}; "
              f"best valid L1 {best_l1:.6f}")
    if start_epoch >= int(cfg.training.epochs):
        print(f"checkpoint already at epoch {start_epoch} >= "
              f"{cfg.training.epochs}; nothing to do")
        writer.close()
        return
    for epoch in range(start_epoch, int(cfg.training.epochs)):
        cnn.train()
        run_l1 = 0.0
        run_n = 0
        run_g = 0.0
        run_update = 0.0
        pbar = tqdm(tr_loader, desc=f"Train E{epoch + 1}/{cfg.training.epochs}")
        for bi, batch in enumerate(pbar):
            xs, gs, s, y, gt, nf, lf, a, mag = _step_batch(
                cnn, obs, batch, device, grad_rms, grad_mode, steps,
                nf_mean, nf_std)
            pred = xs[-1]
            loss = F.l1_loss(pred, gt)
            if args.edge_weight > 0:
                em = _edge_mask(gt).to(pred.dtype)
                loss = loss + args.edge_weight * (
                    (pred - gt).abs() * em).flatten(1).sum() / (
                    em.flatten(1).sum().clamp_min(1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            b = pred.size(0)
            run_l1 += float(loss.item()) * b
            run_n += b
            run_g += float(torch.stack([g.abs().mean() for g in gs]).mean().item()) * b
            run_update += float((xs[-1] - xs[-2]).abs().mean().item()) * b
            if bi % max(int(cfg.training.log_interval), 1) == 0:
                pbar.set_postfix({
                    "l1": f"{run_l1 / max(run_n, 1):.5f}",
                    "g": f"{run_g / max(run_n, 1):.4f}",
                    "du": f"{run_update / max(run_n, 1):.5f}",
                    "lr": f"{opt.param_groups[0]['lr']:.2e}",
                })
        sched.step()
        train_l1 = run_l1 / max(run_n, 1)
        valid = evaluate(cnn, obs, va_loader, device, grad_rms, grad_mode,
                         steps, nf_mean, nf_std)
        writer.add_scalar("train/l1", train_l1, epoch + 1)
        writer.add_scalar("train/grad_abs_mean", run_g / max(run_n, 1),
                          epoch + 1)
        writer.add_scalar("train/update_abs_mean",
                          run_update / max(run_n, 1), epoch + 1)
        writer.add_scalar("valid/l1", valid["l1"], epoch + 1)
        writer.add_scalar("valid/psnr", valid["psnr"], epoch + 1)
        writer.add_scalar("valid/ssim", valid["ssim"], epoch + 1)
        writer.add_scalar("valid/l1_init", valid["l1_init"], epoch + 1)
        writer.add_scalar("valid/edge", valid["edge"], epoch + 1)
        writer.add_scalar("valid/edge_init", valid["edge_init"], epoch + 1)
        for k, v in enumerate(valid["per_step_l1"]):
            writer.add_scalar(f"valid/step_{k}_l1", v, epoch + 1)
        print(f"E{epoch + 1}: train L1 {train_l1:.6f} | valid L1 "
              f"{valid['l1']:.6f} PSNR {valid['psnr']:.3f} SSIM "
              f"{valid['ssim']:.4f} | edge {valid['edge']:.6f} "
              f"(init {valid['edge_init']:.6f}) | init L1 "
              f"{valid['l1_init']:.6f} | "
              f"steps {[round(v, 6) for v in valid['per_step_l1']]}")

        if (epoch + 1) % max(int(cfg.training.save_interval), 1) == 0:
            _save(os.path.join(ckpt_dir, f"model_at_epoch_{epoch + 1:03d}.dat"),
                  cnn, opt, sched, cfg, epoch + 1, valid, grad_rms,
                  nf_mean, nf_std, tr, va)
        if valid["l1"] < best_l1:
            best_l1 = valid["l1"]
            best_epoch = epoch + 1
            _save(os.path.join(ckpt_dir, "best.dat"), cnn, opt, sched, cfg,
                  epoch + 1, valid, grad_rms, nf_mean, nf_std, tr, va)
            print(f"  new best valid L1 {best_l1:.6f} (epoch {best_epoch})")

    writer.close()
    print(f"done; best valid L1 {best_l1:.6f} at epoch {best_epoch}")
    print(f"checkpoints: {ckpt_dir}")


if __name__ == "__main__":
    main()
