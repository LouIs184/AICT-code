#!/usr/bin/env python3
"""Apply the frozen PnP denoiser to an existing raw projection volume.

Use case (Deepseek doc 26 §8): take the output of another pipeline (e.g. the
G2 small-CNN step-6 prediction) and pass it through the trained denoiser
without re-running the physics iteration.

Input / output are headerless little-endian float32 volumes of shape
``(views, H, W)`` in **physical line-integral units**; internally the volume
is divided by ``clip_max`` (taken from the checkpoint unless overridden),
denoised, and multiplied back.

Example::

    python scripts/denoise_raw.py \
      --checkpoint runs/Denoiser_varNF_hi/checkpoints/best.dat \
      --sigma 5e-4 \
      --input  runs/iter_full30_grad6_19_20_raw/19/dose_1e8/pred_step6.raw \
      --output runs/iter6_denoise_hi_s5e4/19/dose_1e8/pred_step6_den.raw
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pnp_common import build_denoiser


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sigma", type=float, required=True,
                    help="Absolute strength in normalized units")
    ap.add_argument("--view-shape", default="256,496")
    ap.add_argument("--clip-max", type=float, default=None,
                    help="Normalization scale; default from checkpoint")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    h, w = [int(v) for v in args.view_shape.split(",")]
    item = h * w * 4
    size = os.path.getsize(args.input)
    if size % item != 0:
        raise ValueError(
            f"input size {size} is not a multiple of {item} "
            f"(view_shape={h}x{w})")
    n = size // item

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, ckpt = build_denoiser(args.checkpoint, device)
    clip = float(args.clip_max if args.clip_max is not None
                 else ckpt.get("clip_max", 0.16))
    if clip <= 0:
        raise ValueError(f"bad clip_max: {clip}")

    src = np.memmap(args.input, dtype="<f4", mode="r", shape=(n, h, w))
    d = os.path.dirname(os.path.abspath(args.output))
    if d:
        os.makedirs(d, exist_ok=True)
    dst = np.memmap(args.output, dtype="<f4", mode="w+", shape=(n, h, w))

    delta_sum = 0.0
    in_max = 0.0
    out_max = 0.0
    for s in range(0, n, args.batch_size):
        b = min(args.batch_size, n - s)
        x = np.array(src[s:s + b], dtype=np.float32)
        t = torch.from_numpy(x).to(device).unsqueeze(1) / clip
        sig = torch.full((b,), float(args.sigma), device=device,
                         dtype=t.dtype)
        with torch.no_grad():
            y = model(t, sig)
        y = (y[:, 0] * clip).cpu().numpy()
        dst[s:s + b] = y
        delta_sum += float(np.abs(y - x).mean()) * b
        in_max = max(in_max, float(np.abs(x).max()))
        out_max = max(out_max, float(np.abs(y).max()))
        print(f"  {min(s + b, n)}/{n}", end="\r", flush=True)
    dst.flush()
    print()
    print(f"views {n}, clip_max {clip:g}, sigma {args.sigma:g}")
    print(f"mean|out-in| {delta_sum / max(n, 1):.6e}; "
          f"max|in| {in_max:.6f}, max|out| {out_max:.6f}")
    print(f"written: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
