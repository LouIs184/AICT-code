#!/usr/bin/env python3
"""Train the forward-operator correction network (doc 19).

The network learns ``r = p_ref - p_low`` on GT ``x = proj_no_pbi / clip_max``.
The correction is added back to ``p_low`` (not to ``x``); see
``src/models/operator_correction.py``.

Example::

    python scripts/train_correction.py \
      --config experiments/corrector_varNF_unet3.yaml

The checkpoint stores the architecture, log-NF statistics, crop/normalization
metadata and the list hashes, so ``build_corrector_from_checkpoint`` can load
it without a YAML.
"""
import argparse
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_correction_config, save_config
from src.data.correction_reader import CorrectionReader, sha256_file
from src.models.operator_correction import build_corrector, rms
from src.utils.io_utils import find_lastest_file


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_loader(ds, batch_size, num_workers, shuffle):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True)


def _build_optimizer(model, cfg):
    name = cfg.optimizer.name
    kwargs = dict(lr=cfg.optimizer.lr,
                  betas=tuple(cfg.optimizer.betas),
                  eps=cfg.optimizer.eps,
                  weight_decay=cfg.optimizer.weight_decay)
    if name == "Adam":
        return torch.optim.Adam(model.parameters(), **kwargs)
    if name == "AdamW":
        return torch.optim.AdamW(model.parameters(), **kwargs)
    raise ValueError(f"unsupported optimizer for correction training: {name}")


def _build_scheduler(optimizer, cfg):
    name = cfg.scheduler.name
    if name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.scheduler.t_max)
    if name == "StepLR":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg.scheduler.step_size,
            gamma=cfg.scheduler.gamma)
    raise ValueError(f"unsupported scheduler for correction training: {name}")


def _save_checkpoint(path, model, optimizer, scheduler, cfg, epoch, valid,
                     train_ds, valid_ds):
    arch = {
        "kind": cfg.model.kind,
        "widths": list(cfg.model.widths),
        "channels": int(cfg.model.channels),
        "scale_mode": cfg.model.scale_mode,
        "s_min": float(cfg.model.s_min),
    }
    torch.save({
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "lr_scheduler": scheduler.state_dict(),
        "arch": arch,
        "nf_log_mean": float(model.nf_log_mean.item()),
        "nf_log_std": float(model.nf_log_std.item()),
        "clip_max": float(train_ds.norm_clip_max),
        "ref_file": train_ds.ref_file,
        "pad": int(train_ds.pad),
        "valid_pad": int(valid_ds.pad),
        "crop_rows": int(train_ds.crop_rows),
        "crop_cols": int(train_ds.crop_cols),
        "view_shape": list(train_ds.view_shape),
        "heads_json": train_ds.meta.get("heads_json", ""),
        "heads_json_sha256": train_ds.meta.get("heads_json_sha256", ""),
        "head_nf": train_ds.meta.get("head_nf", {}),
        "valid_head_nf": valid_ds.meta.get("head_nf", {}),
        "train_list": os.path.abspath(train_ds.list_txt),
        "train_list_sha256": sha256_file(train_ds.list_txt),
        "valid_list": os.path.abspath(valid_ds.list_txt),
        "valid_list_sha256": sha256_file(valid_ds.list_txt),
        "epoch": int(epoch),
        "valid": valid,
    }, path)


@torch.no_grad()
def evaluate(model, loader, device):
    """Per-head E0/E1/rho on the validation list."""
    model.eval()
    stats = {}
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        p_low = batch["p_low"].to(device, non_blocking=True)
        p_ref = batch["p_ref"].to(device, non_blocking=True)
        nf = batch["nf"].to(device, non_blocking=True)
        heads = batch["head"]
        if isinstance(heads, str):
            heads = [heads]

        p_corr, _ = model(x, p_low, nf)
        e0 = rms(p_low - p_ref)
        e1 = rms(p_corr - p_ref)
        sig = rms(p_ref - x)
        for j, head in enumerate(heads):
            s = stats.setdefault(head, {"views": 0, "e0_sq": 0.0,
                                        "e1_sq": 0.0, "sig_sq": 0.0})
            s["views"] += 1
            s["e0_sq"] += float(e0[j].pow(2).item())
            s["e1_sq"] += float(e1[j].pow(2).item())
            s["sig_sq"] += float(sig[j].pow(2).item())

    out = {}
    for head in sorted(stats):
        s = stats[head]
        n = max(s["views"], 1)
        e0 = float(np.sqrt(s["e0_sq"] / n))
        e1 = float(np.sqrt(s["e1_sq"] / n))
        sig = float(np.sqrt(s["sig_sq"] / n))
        out[head] = {
            "views": s["views"],
            "e0": e0,
            "e1": e1,
            "ratio": e1 / max(e0, 1e-12),
            "rho0": e0 / max(sig, 1e-12),
            "rho1": e1 / max(sig, 1e-12),
        }
    ratios = [v["ratio"] for v in out.values()]
    out["_mean_ratio"] = float(np.mean(ratios)) if ratios else float("inf")
    out["_worst_ratio"] = float(np.max(ratios)) if ratios else float("inf")
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", "-c", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--save-dir", type=str, default=None)
    ap.add_argument("--log-dir", type=str, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--gpu", type=str, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    cfg = load_correction_config(args.config)
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.data.batch_size = args.batch_size
    if args.lr is not None:
        cfg.optimizer.lr = args.lr
    if args.save_dir is not None:
        cfg.training.save_dir = args.save_dir
    if args.log_dir is not None:
        cfg.training.log_dir = args.log_dir
    if args.num_workers is not None:
        cfg.data.num_workers = args.num_workers
    if args.resume:
        cfg.training.resume = True

    _set_seed(cfg.experiment.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dc = cfg.data
    data_kwargs = dict(
        ref_file=dc.ref_file,
        norm_clip_max=dc.norm_clip_max,
        crop_rows=dc.crop_rows,
        crop_cols=dc.crop_cols,
        pad=dc.pad,
        view_shape=tuple(dc.view_shape),
        heads_json=dc.heads_json,
    )
    train_ds = CorrectionReader(
        dc.train_txt, os.path.join(dc.cache_dir, "train"), **data_kwargs)
    valid_ds = CorrectionReader(
        dc.valid_txt, os.path.join(dc.cache_dir, "valid"), **data_kwargs)

    if int(train_ds.pad) != int(valid_ds.pad):
        raise ValueError(
            f"train cache pad={train_ds.pad} != valid cache pad={valid_ds.pad}")
    sha_train = train_ds.meta.get("heads_json_sha256", "")
    sha_valid = valid_ds.meta.get("heads_json_sha256", "")
    if sha_train and sha_valid and sha_train != sha_valid:
        raise ValueError(
            "train/valid caches were built from different heads tables; "
            "rebuild both caches from the same table")

    train_loader = _build_loader(train_ds, dc.batch_size,
                                 dc.num_workers, dc.shuffle)
    valid_loader = _build_loader(valid_ds, dc.valid_batch_size,
                                 dc.num_workers, False)

    mc = cfg.model
    model = build_corrector(kind=mc.kind, widths=mc.widths,
                            channels=mc.channels,
                            scale_mode=mc.scale_mode, s_min=mc.s_min)
    log_nf = np.log(train_ds.nfs.astype(np.float64))
    model.set_nf_stats(float(log_nf.mean()), float(log_nf.std(ddof=0)))
    model = model.to(device)

    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)

    save_dir = cfg.training.save_dir
    ckpt_dir = os.path.join(save_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    now = datetime.now().strftime("%m-%d_%H-%M-%S")
    run_dir = os.path.join(cfg.training.log_dir, cfg.experiment.name, now)
    os.makedirs(run_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=run_dir)
    save_config(cfg, os.path.join(run_dir, "config.yaml"))
    save_config(cfg, os.path.join(ckpt_dir, "config.yaml"))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device: {device}  params: {n_params/1e6:.3f} M")
    print(f"train: {len(train_ds)} views  valid: {len(valid_ds)} views")
    print(f"nf log stats: mean={float(model.nf_log_mean):.4f} "
          f"std={float(model.nf_log_std):.4f}")
    print(f"checkpoints: {ckpt_dir}")
    print(f"logs: {run_dir}")

    start_epoch = 0
    best_ratio = float("inf")
    if cfg.training.resume:
        try:
            ckpt_path = find_lastest_file(ckpt_dir)
        except (FileNotFoundError, IndexError):
            ckpt_path = None
        if ckpt_path is not None:
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["lr_scheduler"])
            start_epoch = int(ckpt.get("epoch", 0))
            print(f"resumed from {ckpt_path} at epoch {start_epoch}")
        best_path = os.path.join(ckpt_dir, "best.dat")
        if os.path.isfile(best_path):
            best_ckpt = torch.load(best_path, map_location="cpu")
            best_ratio = float(best_ckpt.get("valid", {}).get(
                "_mean_ratio", float("inf")))
            print(f"best valid ratio so far: {best_ratio:.4f}")

    epochs = cfg.training.epochs
    for epoch in range(start_epoch, epochs):
        model.train()
        loss_sum = 0.0
        seen = 0
        t0 = time.time()
        pbar = tqdm(train_loader, desc=f"Train Epoch {epoch + 1}",
                    leave=False)
        for step, batch in enumerate(pbar):
            x = batch["x"].to(device, non_blocking=True)
            p_low = batch["p_low"].to(device, non_blocking=True)
            p_ref = batch["p_ref"].to(device, non_blocking=True)
            nf = batch["nf"].to(device, non_blocking=True)

            p_corr, r_pred = model(x, p_low, nf)
            r_tgt = p_ref - p_low
            if model.scale_mode == "signal":
                s = rms(p_low - x).view(-1, 1, 1, 1).detach().clamp_min(
                    model.s_min)
                loss = F.l1_loss(r_pred / s, r_tgt / s)
            else:
                loss = F.l1_loss(r_pred, r_tgt)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            n = x.size(0)
            loss_sum += float(loss.item()) * n
            seen += n
            if step % max(cfg.training.log_interval, 1) == 0:
                pbar.set_postfix({"L1": f"{loss.item():.6f}"})

        scheduler.step()
        train_loss = loss_sum / max(seen, 1)
        valid = evaluate(model, valid_loader, device)
        dt = time.time() - t0

        writer.add_scalar("loss/train_l1", train_loss, epoch + 1)
        for head, v in valid.items():
            if head.startswith("_"):
                continue
            writer.add_scalar(f"valid/{head}_ratio", v["ratio"], epoch + 1)
            writer.add_scalar(f"valid/{head}_rho", v["rho1"], epoch + 1)
        writer.add_scalar("valid/mean_ratio", valid["_mean_ratio"], epoch + 1)

        print(f"Epoch {epoch + 1:03d}  L1 {train_loss:.6f}  "
              f"mean E1/E0 {valid['_mean_ratio']:.4f}  "
              f"worst {valid['_worst_ratio']:.4f}  ({dt:.0f}s)")
        for head, v in valid.items():
            if head.startswith("_"):
                continue
            print(f"  head {head}: E0 {v['e0']:.4e}  E1 {v['e1']:.4e}  "
                  f"E1/E0 {v['ratio']:.3f}  rho0 {v['rho0']:.3f}  "
                  f"rho1 {v['rho1']:.3f}")

        if (epoch + 1) % max(cfg.training.save_interval, 1) == 0:
            path = os.path.join(ckpt_dir,
                                f"model_at_epoch_{epoch + 1:03d}.dat")
            _save_checkpoint(path, model, optimizer, scheduler, cfg,
                             epoch + 1, valid, train_ds, valid_ds)
            print(f"  saved {path}")

        if valid["_mean_ratio"] < best_ratio:
            best_ratio = valid["_mean_ratio"]
            best_path = os.path.join(ckpt_dir, "best.dat")
            _save_checkpoint(best_path, model, optimizer, scheduler, cfg,
                             epoch + 1, valid, train_ds, valid_ds)
            print(f"  new best: {best_ratio:.4f} -> {best_path}")

    writer.close()
    print("Training complete.")


if __name__ == "__main__":
    main()
