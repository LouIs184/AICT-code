#!/usr/bin/env python3
"""Build the p_low / p_ref cache for correction-network training (doc 19).

For every ``input label view`` line, the label is ``proj_no_pbi.raw`` (GT) and
the reference is ``proj_pbi.raw`` in the same directory.  Both are cropped and
divided by ``clip_max`` (no clipping), and the analytic operator is evaluated on
the GT to produce ``p_low``.

Output::

    <out>/p_low.npy   (N, H, W) float32
    <out>/p_ref.npy   (N, H, W) float32
    <out>/meta.json
    <out>/baseline_by_head.csv

Example::

    python scripts/build_correction_cache.py \
      --list varNF_list/train_varNF_views.txt \
      --out cache/varNF_correction/train \
      --verify 20
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.correction_reader import (head_from_path, read_view_list,
                                       sha256_file)
from src.data.proj_reader import crop_projection, nf_from_az, read_raw_view
from src.models import PhysConsistency


def _resolve(path, data_root):
    if os.path.isabs(path) or not data_root:
        return path
    return os.path.join(data_root, path)


def _crop_shape(view_shape, crop_rows, crop_cols):
    h = view_shape[0] - 2 * crop_rows if crop_rows > 0 else view_shape[0]
    w = view_shape[1] - 2 * crop_cols if crop_cols > 0 else view_shape[1]
    return int(h), int(w)


def _read_norm(path, view_idx, view_shape, crop_rows, crop_cols, clip_max):
    a = read_raw_view(path, view_idx, view_shape)
    a = crop_projection(a, crop_rows, crop_cols)
    return a.astype(np.float32) / np.float32(clip_max)


def _preflight(rows, view_shape, ref_file, data_root, clip_max):
    item = int(np.prod(view_shape)) * 4
    missing = []
    for input_path, label_path, view_idx in rows:
        label_path = _resolve(label_path, data_root)
        ref_path = os.path.join(os.path.dirname(label_path), ref_file)
        for p in (label_path, ref_path):
            if not os.path.isfile(p):
                missing.append(p)
                continue
            size = os.path.getsize(p)
            if size % item != 0:
                raise ValueError(
                    f"{p}: size {size} is not a multiple of {item} "
                    f"(view_shape={view_shape})")
            n_views = size // item
            if not (0 <= view_idx < n_views):
                raise ValueError(
                    f"{p}: view {view_idx} out of range (n_views={n_views})")
    if missing:
        raise FileNotFoundError(
            "missing files (first 5):\n  " + "\n  ".join(missing[:5]))


def _load_nf_table(path):
    with open(path, encoding="utf-8") as f:
        table = json.load(f)
    return {
        str(h).zfill(2): nf_from_az(az[0], az[1])
        for h, az in table.items()
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="")
    ap.add_argument("--ref-file", default="proj_pbi.raw")
    ap.add_argument("--clip-max", type=float, default=0.16)
    ap.add_argument("--pad", type=int, default=8)
    ap.add_argument("--crop-rows", type=int, default=122)
    ap.add_argument("--crop-cols", type=int, default=2)
    ap.add_argument("--view-shape", type=int, nargs=2, default=[500, 500])
    ap.add_argument("--heads-json", default="./Options/varNF_heads.json")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--verify", type=int, default=20)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    view_shape = tuple(int(v) for v in args.view_shape)
    crop_h, crop_w = _crop_shape(view_shape, args.crop_rows, args.crop_cols)

    rows = read_view_list(args.list)
    if not rows:
        sys.exit(f"empty list: {args.list}")
    _preflight(rows, view_shape, args.ref_file, args.data_root, args.clip_max)
    nf_by_head = _load_nf_table(args.heads_json)

    os.makedirs(args.out, exist_ok=True)
    p_low_path = os.path.join(args.out, "p_low.npy")
    p_ref_path = os.path.join(args.out, "p_ref.npy")
    if not args.overwrite and (os.path.exists(p_low_path) or
                               os.path.exists(p_ref_path)):
        sys.exit(f"{args.out} already has a cache; pass --overwrite to rebuild")

    n = len(rows)
    p_low_mm = np.lib.format.open_memmap(
        p_low_path, mode="w+", dtype="float32", shape=(n, crop_h, crop_w))
    p_ref_mm = np.lib.format.open_memmap(
        p_ref_path, mode="w+", dtype="float32", shape=(n, crop_h, crop_w))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.device.startswith("cuda") and device.type == "cpu":
        print("WARNING: CUDA unavailable, building the cache on CPU")
    phys = PhysConsistency(float(args.clip_max), args.pad).to(device).eval()

    stats = {}
    heads = [head_from_path(label) for _, label, _ in rows]
    nfs = []
    for head in heads:
        if head not in nf_by_head:
            sys.exit(f"head {head} not in {args.heads_json}")
        nfs.append(nf_by_head[head])

    for start in range(0, n, args.batch_size):
        end = min(start + args.batch_size, n)
        x_list, m_list = [], []
        for i in range(start, end):
            input_path, label_path, view_idx = rows[i]
            label_path = _resolve(label_path, args.data_root)
            ref_path = os.path.join(os.path.dirname(label_path), args.ref_file)
            x_list.append(_read_norm(label_path, view_idx, view_shape,
                                     args.crop_rows, args.crop_cols,
                                     args.clip_max))
            m_list.append(_read_norm(ref_path, view_idx, view_shape,
                                     args.crop_rows, args.crop_cols,
                                     args.clip_max))

        x = torch.from_numpy(np.stack(x_list)[:, None]).to(device)
        m = torch.from_numpy(np.stack(m_list)[:, None]).to(device)
        nf = torch.tensor(nfs[start:end], dtype=torch.float32, device=device)

        with torch.no_grad():
            p_low = phys(x, nf)

        p_low_np = p_low.detach().cpu().numpy()[:, 0].astype(np.float32)
        m_np = m.detach().cpu().numpy()[:, 0].astype(np.float32)
        p_low_mm[start:end] = p_low_np
        p_ref_mm[start:end] = m_np

        # Per-head baseline statistics (float64 accumulators).
        err = (p_low.double() - m.double())
        sig = (m.double() - x.double())
        for j in range(end - start):
            head = heads[start + j]
            s = stats.setdefault(head, {"views": 0, "sig_sq": 0.0,
                                        "err_sq": 0.0, "n_pix": 0})
            s["views"] += 1
            s["sig_sq"] += float(sig[j].pow(2).sum().item())
            s["err_sq"] += float(err[j].pow(2).sum().item())
            s["n_pix"] += int(sig[j].numel())

        print(f"  {end}/{n}", end="\r", flush=True)

    p_low_mm.flush()
    p_ref_mm.flush()
    del p_low_mm, p_ref_mm
    print(f"\ncache written: {args.out}  ({n} views, {crop_h}x{crop_w})")

    # Per-head baseline CSV.
    csv_path = os.path.join(args.out, "baseline_by_head.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("head,nf,views,sig_rms,err_rms,rho\n")
        for head in sorted(stats):
            s = stats[head]
            sig_rms = np.sqrt(s["sig_sq"] / max(s["n_pix"], 1))
            err_rms = np.sqrt(s["err_sq"] / max(s["n_pix"], 1))
            rho = err_rms / max(sig_rms, 1e-12)
            f.write(f"{head},{nf_by_head[head]:.6g},{s['views']},"
                    f"{sig_rms:.6e},{err_rms:.6e},{rho:.6f}\n")
    print(f"baseline: {csv_path}")

    meta = {
        "list": os.path.abspath(args.list),
        "list_sha256": sha256_file(args.list),
        "n": n,
        "shape": [crop_h, crop_w],
        "view_shape": list(view_shape),
        "dtype": "float32",
        "clip_max": float(args.clip_max),
        "pad": int(args.pad),
        "crop_rows": int(args.crop_rows),
        "crop_cols": int(args.crop_cols),
        "ref_file": args.ref_file,
        "heads_json": os.path.abspath(args.heads_json),
        "heads_json_sha256": (sha256_file(args.heads_json)
                              if os.path.isfile(args.heads_json) else ""),
        # Actual NF values baked into p_low; the reader uses these as the
        # source of truth and rejects a changed heads table.
        "head_nf": {h: float(v) for h, v in sorted(nf_by_head.items())},
        "p_low_file": "p_low.npy",
        "p_ref_file": "p_ref.npy",
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"meta: {os.path.join(args.out, 'meta.json')}")

    # Verify a few random samples against a fresh operator evaluation.
    if args.verify > 0:
        p_low_mm = np.load(p_low_path, mmap_mode="r")
        p_ref_mm = np.load(p_ref_path, mmap_mode="r")
        idxs = random.sample(range(n), min(args.verify, n))
        x_list, m_list = [], []
        for i in idxs:
            _, label_path, view_idx = rows[i]
            label_path = _resolve(label_path, args.data_root)
            ref_path = os.path.join(os.path.dirname(label_path), args.ref_file)
            x_list.append(_read_norm(label_path, view_idx, view_shape,
                                     args.crop_rows, args.crop_cols,
                                     args.clip_max))
            m_list.append(_read_norm(ref_path, view_idx, view_shape,
                                     args.crop_rows, args.crop_cols,
                                     args.clip_max))
        x = torch.from_numpy(np.stack(x_list)[:, None]).to(device)
        m = torch.from_numpy(np.stack(m_list)[:, None]).to(device)
        nf = torch.tensor([nfs[i] for i in idxs], dtype=torch.float32,
                          device=device)
        with torch.no_grad():
            p_low = phys(x, nf).detach().cpu().numpy()[:, 0]
        cache_p_low = np.stack([np.array(p_low_mm[i]) for i in idxs])
        cache_p_ref = np.stack([np.array(p_ref_mm[i]) for i in idxs])
        d_low = float(np.abs(cache_p_low - p_low.astype(np.float32)).max())
        d_ref = float(np.abs(cache_p_ref - np.stack(m_list)).max())
        print(f"verify ({len(idxs)} samples): max |p_low-cache|={d_low:.3e}, "
              f"max |p_ref-cache|={d_ref:.3e}")
        if d_low > 1e-5 or d_ref > 1e-6:
            print("WARNING: cache verification difference is larger than expected")


if __name__ == "__main__":
    main()
