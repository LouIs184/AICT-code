"""Clean-projection reader for the PnP denoiser (GPT doc 25).

Each list line is ``input label view`` -- the same lists used by the recovery
model.  The clean target is ``label`` (``proj_no_pbi.raw``); the SMO input is
not needed here because training pairs are made by adding Gaussian noise to
the clean target in the normalized domain.

Preprocessing matches :class:`proj_reader` exactly: crop
``(crop_rows, crop_cols)`` from 500x500 and ``clip(a, 0, clip_max)/clip_max``.
The noise is added *after* this step (see ``scripts/train_denoiser.py``), so
the noisy input is not clipped a second time.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from .correction_reader import head_from_path, read_view_list
from .proj_reader import crop_projection, read_raw_view


class DenoiseReader(Dataset):
    """Normalized clean absorption projections.

    Args:
        list_txt: ``input label view`` list (label = clean GT).
        clip_max: normalization scale (0.16 for varNF).
        crop_rows, crop_cols: crop from the 500x500 raw views.
        view_shape: raw per-view shape before cropping.
        clip: clip the clean target to ``[0, clip_max]`` before dividing.
            Kept switchable so the preprocessing can be audited.
    """

    def __init__(self, list_txt, clip_max=0.16, crop_rows=122, crop_cols=2,
                 view_shape=(500, 500), clip=True):
        self.list_txt = list_txt
        self.rows = read_view_list(list_txt)
        self.n = len(self.rows)
        self.clip_max = float(clip_max)
        self.crop_rows = int(crop_rows)
        self.crop_cols = int(crop_cols)
        self.view_shape = tuple(int(v) for v in view_shape)
        self.clip = bool(clip)
        self.heads = [head_from_path(r[1]) for r in self.rows]

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        _, label_path, view_idx = self.rows[index]
        a = read_raw_view(label_path, view_idx, self.view_shape)
        a = crop_projection(a, self.crop_rows, self.crop_cols)
        if self.clip:
            a = np.clip(a, 0, self.clip_max)
        a = (a / self.clip_max).astype(np.float32)
        return {
            "clean": torch.from_numpy(a[None]),
            "head": self.heads[index],
            "view": int(view_idx),
        }
