"""Reader for the iterative-unrolling cache (doc 23).

The cache contains five arrays per split::

    x0.npy   B(s)
    g0.npy   grad_x 0.5*mean((F_NF(x0)-y)^2)
    s.npy    SMO output (B input)
    y.npy    SMO-before measurement (4th image)
    gt.npy   proj_no_pbi

All arrays are ``(N, H, W)`` float32, cropped and normalized exactly like the
recovery model.  ``meta.json`` pins the list, B checkpoint, crop, observation
operator and per-head NF; the reader rejects a mismatched cache.
"""
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from .correction_reader import read_view_list, sha256_file, head_from_path


class IterativeReader(Dataset):
    def __init__(self, list_txt, cache_dir, clip_max=0.16, crop_rows=122,
                 crop_cols=2, view_shape=(500, 500), heads_json="",
                 grad_band="full", verify=True):
        self.list_txt = list_txt
        self.cache_dir = cache_dir
        self.rows = read_view_list(list_txt)
        self.n = len(self.rows)
        self.clip_max = float(clip_max)
        self.crop_rows = int(crop_rows)
        self.crop_cols = int(crop_cols)
        self.view_shape = tuple(int(v) for v in view_shape)
        self.grad_band = str(grad_band)

        meta_path = os.path.join(cache_dir, "meta.json")
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(f"cache meta not found: {meta_path}")
        with open(meta_path, encoding="utf-8") as f:
            self.meta = json.load(f)

        if verify:
            self._verify(meta_path, heads_json)

        def _load(name):
            p = os.path.join(cache_dir, f"{name}.npy")
            if not os.path.isfile(p):
                raise FileNotFoundError(f"cache array not found: {p}")
            a = np.load(p, mmap_mode="r")
            if a.shape[0] != self.n:
                raise ValueError(
                    f"{p}: {a.shape[0]} views, list has {self.n}")
            return a

        self.x0 = _load("x0")
        self.g0 = _load("g0")
        self.s = _load("s")
        self.y = _load("y")
        self.gt = _load("gt")
        self.shape = tuple(self.x0.shape[1:])
        self.heads = [head_from_path(r[0]) for r in self.rows]
        self.head_nf = {str(k).zfill(2): float(v)
                        for k, v in self.meta.get("head_nf", {}).items()}
        self.head_az = {str(k).zfill(2): (float(v[0]), float(v[1]))
                        for k, v in self.meta.get("head_az", {}).items()}
        self.grad_rms = float(self.meta["grad_rms"])
        self.nf_log_mean = float(self.meta["nf_log_mean"])
        self.nf_log_std = float(self.meta["nf_log_std"])

    def _verify(self, meta_path, heads_json):
        m = self.meta
        if m.get("list_sha256") and os.path.isfile(self.list_txt):
            if sha256_file(self.list_txt) != m["list_sha256"]:
                raise ValueError(
                    f"list hash mismatch: {self.list_txt} != cache meta")
        if int(m.get("views", -1)) != self.n:
            raise ValueError(
                f"cache views {m.get('views')} != list views {self.n}")
        if heads_json and m.get("heads_json_sha256"):
            if sha256_file(heads_json) != m["heads_json_sha256"]:
                raise ValueError(
                    f"heads_json hash mismatch: {heads_json} != cache meta")
        if int(m.get("crop_rows", 0)) != self.crop_rows or \
                int(m.get("crop_cols", 0)) != self.crop_cols:
            raise ValueError("cache crop != reader crop")
        if list(m.get("view_shape", [])) != list(self.view_shape):
            raise ValueError("cache view_shape != reader view_shape")
        if abs(float(m.get("clip_max", -1)) - self.clip_max) > 1e-9:
            raise ValueError("cache clip_max != reader clip_max")
        band = str(m.get("grad_band", "full"))
        if band != self.grad_band:
            raise ValueError(
                f"cache grad_band={band!r} != expected {self.grad_band!r}")

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        head = self.heads[idx]
        nf = self.head_nf[head]
        a, z = self.head_az[head]
        def _t(a):
            # copy: the npy arrays are read-only memmaps; the model expects a
            # writable (1,H,W) tensor per view.
            return torch.from_numpy(
                np.array(a[idx], dtype=np.float32, copy=True))[None]

        return {
            "x0": _t(self.x0),
            "g0": _t(self.g0),
            "s": _t(self.s),
            "y": _t(self.y),
            "gt": _t(self.gt),
            "nf": torch.tensor(nf, dtype=torch.float32),
            "head": head,
            "pixel_size": torch.tensor(a, dtype=torch.float32),
            "mag": torch.tensor(1.0 + z / 1e6, dtype=torch.float32),
        }
