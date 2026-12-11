"""Dataset for forward-operator correction (doc 19).

Each sample returns:

* ``x``       -- GT absorption line integral, normalized by ``clip_max``
                 (divide only, no clipping);
* ``p_low``   -- cached analytic propagation ``PhysConsistency(x, nf)``;
* ``p_ref``   -- cached clean high-resolution propagation ``proj_pbi``;
* ``nf``      -- Fresnel number parsed from the head id;
* ``head``    -- two-digit head id.

The cache is built by ``scripts/build_correction_cache.py``.  The list file has
the same ``input label view`` format as :class:`proj_reader`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from .proj_reader import crop_projection, nf_from_az, read_raw_view


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_view_list(list_txt):
    """Read ``input label view`` lines, skipping blanks."""
    with open(list_txt, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    rows = []
    for ln in lines:
        parts = ln.split()
        if len(parts) != 3:
            raise ValueError(
                f"bad line in {list_txt}: expected 'input label view', got {ln!r}")
        rows.append((parts[0], parts[1], int(parts[2])))
    return rows


def head_from_path(path):
    m = re.search(r"/(\d{2})/dose_", path.replace("\\", "/"))
    if m is None:
        raise ValueError(f"cannot parse head id from path: {path}")
    return m.group(1)


class CorrectionReader(Dataset):
    """Read GT + cached p_low/p_ref for correction-network training."""

    def __init__(self, list_txt, cache_dir, ref_file="proj_pbi.raw",
                 norm_clip_max=0.16, crop_rows=0, crop_cols=0, pad=8,
                 view_shape=(500, 500), heads_json="", with_input=False,
                 verify=True):
        self.list_txt = list_txt
        self.rows = read_view_list(list_txt)
        self.cache_dir = cache_dir
        self.ref_file = ref_file
        self.norm_clip_max = float(norm_clip_max)
        self.crop_rows = int(crop_rows)
        self.crop_cols = int(crop_cols)
        self.pad = int(pad)
        self.view_shape = tuple(int(v) for v in view_shape)
        self.with_input = bool(with_input)

        if self.norm_clip_max <= 0:
            raise ValueError("norm_clip_max must be positive")

        self.meta = self._read_meta()
        if verify:
            self._validate_meta()

        self.heads = [head_from_path(label) for _, label, _ in self.rows]
        self.nfs = np.asarray(self._build_nfs(heads_json), dtype=np.float64)
        self.p_low = self._load_array(self.meta.get("p_low_file", "p_low.npy"))
        self.p_ref = self._load_array(self.meta.get("p_ref_file", "p_ref.npy"))

    def _read_meta(self):
        path = os.path.join(self.cache_dir, "meta.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"cache metadata not found: {path}. Run "
                "scripts/build_correction_cache.py first.")
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _load_array(self, name):
        path = name if os.path.isabs(name) else os.path.join(self.cache_dir, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"cache array not found: {path}")
        arr = np.load(path, mmap_mode="r")
        if arr.ndim != 3 or arr.shape[0] != len(self.rows):
            raise ValueError(
                f"{path}: expected shape (N, H, W) with N={len(self.rows)}, "
                f"got {arr.shape}")
        want_hw = tuple(int(v) for v in self.meta.get("shape", []))
        if want_hw and tuple(arr.shape[1:]) != want_hw:
            raise ValueError(
                f"{path}: expected per-view shape {want_hw}, "
                f"got {tuple(arr.shape[1:])}")
        return arr

    def _validate_meta(self):
        meta = self.meta
        shape = tuple(int(v) for v in meta.get("shape", []))
        if shape != self.view_shape:
            # meta["shape"] is (H, W) after crop; view_shape is the raw shape.
            crop_h = (self.view_shape[0] - 2 * self.crop_rows
                      if self.crop_rows > 0 else self.view_shape[0])
            crop_w = (self.view_shape[1] - 2 * self.crop_cols
                      if self.crop_cols > 0 else self.view_shape[1])
            if shape != (crop_h, crop_w):
                raise ValueError(
                    f"cache shape {shape} does not match crop of view_shape "
                    f"{self.view_shape} (expected {(crop_h, crop_w)})")

        checks = [
            ("n", len(self.rows)),
            ("clip_max", self.norm_clip_max),
            ("crop_rows", self.crop_rows),
            ("crop_cols", self.crop_cols),
            ("pad", self.pad),
            ("ref_file", self.ref_file),
        ]
        for key, got in checks:
            if key not in meta:
                raise ValueError(f"cache meta.json missing {key!r}")
            want = meta[key]
            if isinstance(got, float):
                ok = abs(float(want) - got) < 1e-9
            else:
                ok = want == got
            if not ok:
                raise ValueError(
                    f"cache {key}={want!r} does not match requested {got!r}; "
                    "rebuild the cache or fix the reader arguments")

        meta_list = meta.get("view_shape")
        if meta_list is not None and tuple(int(v) for v in meta_list) != self.view_shape:
            raise ValueError(
                f"cache view_shape={meta_list} does not match {self.view_shape}")

        list_sha = meta.get("list_sha256")
        if list_sha != sha256_file(self.list_txt):
            raise ValueError(
                "cache was built from a different list file "
                f"(sha256 mismatch for {self.list_txt}); rebuild the cache")

    def _build_nfs(self, heads_json):
        """Return the per-head NF that was actually used to build p_low.

        The cache stores ``head_nf`` (the values baked into p_low).  If a heads
        table is also supplied, it is only accepted when it agrees; otherwise a
        changed table could silently pair an old p_low with a new NF.
        """
        meta_nf = self.meta.get("head_nf")
        cached_nf = None
        if meta_nf:
            cached_nf = {
                str(h).zfill(2): float(v) for h, v in meta_nf.items()
            }

        if heads_json:
            path = heads_json
            if not os.path.isfile(path):
                raise FileNotFoundError(f"heads_json not found: {path}")
        else:
            path = self.meta.get("heads_json", "")
            if path and not os.path.isfile(path):
                # The cache still has head_nf; the table is only needed when
                # the cache predates head_nf.
                path = ""

        table_nf = None
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                table = json.load(f)
            table_nf = {
                str(h).zfill(2): nf_from_az(az[0], az[1])
                for h, az in table.items()
            }

        if cached_nf is None:
            if table_nf is None:
                raise ValueError(
                    "cache has no head_nf and no readable heads table; "
                    "rebuild the cache with the current build_correction_cache.py")
            nf_by_head = table_nf
        else:
            nf_by_head = dict(cached_nf)
            if table_nf is not None:
                for head in set(self.heads):
                    if head not in table_nf:
                        raise ValueError(
                            f"head {head} missing from heads table {path}")
                    a = nf_by_head.get(head)
                    b = table_nf[head]
                    if a is None or abs(a - b) > 1e-9 * max(
                            abs(a), abs(b), 1.0):
                        raise ValueError(
                            f"heads table NF for head {head} changed "
                            f"({a!r} cached vs {b!r} in {path}); rebuild the "
                            "cache or restore the original table")

        out = []
        for head in self.heads:
            if head not in nf_by_head:
                raise KeyError(f"head {head} not in the NF table")
            out.append(nf_by_head[head])
        return out

    def __len__(self):
        return len(self.rows)

    def _read_norm(self, path, view_idx, clip=True):
        a = read_raw_view(path, view_idx, self.view_shape)
        a = crop_projection(a, self.crop_rows, self.crop_cols)
        if clip:
            a = np.clip(a, 0, self.norm_clip_max)
        return a / self.norm_clip_max

    def __getitem__(self, index):
        input_path, label_path, view_idx = self.rows[index]
        x = self._read_norm(label_path, view_idx, clip=False)
        p_low = np.array(self.p_low[index], dtype=np.float32, copy=True)
        p_ref = np.array(self.p_ref[index], dtype=np.float32, copy=True)

        out = {
            "x": torch.from_numpy(x[np.newaxis, ...].astype(np.float32)),
            "p_low": torch.from_numpy(p_low[np.newaxis, ...]),
            "p_ref": torch.from_numpy(p_ref[np.newaxis, ...]),
            "nf": torch.tensor(float(self.nfs[index]), dtype=torch.float32),
            "head": self.heads[index],
        }
        if self.with_input:
            inp = self._read_norm(input_path, view_idx, clip=True)
            out["input"] = torch.from_numpy(
                inp[np.newaxis, ...].astype(np.float32))
        return out
