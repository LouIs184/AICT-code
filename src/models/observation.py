"""Observation operator for the iteration-unrolling experiment (doc 23).

The simulation pipeline is::

    post-log propagation p
      -> intensity I = exp(-p)
      -> focal-spot MTF convolution (XuConvFocalSpot, source_name='mps')
      -> Poisson/dark-current noise
      -> post-log measurement y

For the physics data term we need a *deterministic* observation prediction.
Noise is not simulated here: the measured image ``y`` already contains it.

The focal-spot convolution is a measured MTF applied in the frequency domain.
The MATLAB implementation (``XuConvFocalSpot.m``) subtracts the image mean,
takes the centered FFT with half-grid frequencies, multiplies by

    interp1(f_v, mtf_v, fy * (mag-1)/mag * ratio)
  * interp1(f_h, mtf_h, fx * (mag-1)/mag * ratio)

and transforms back.  ``xufft`` below is the same centered FFT used by
``physics_prop.phys_forward`` and mirrors MATLAB's ``Xufft2Ver2``.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .physics_prop import phys_forward, xufft


def _load_curve(path):
    import scipy.io as sio
    d = sio.loadmat(path)
    f = np.asarray(d["f"], dtype=np.float64).squeeze()
    m = np.asarray(d["mtf"], dtype=np.float64).squeeze()
    if f.ndim != 1 or m.ndim != 1 or f.size != m.size:
        raise ValueError(f"bad MTF file: {path}")
    order = np.argsort(f)
    return f[order], m[order]


class FocalSpotMTF(nn.Module):
    """MATLAB ``XuConvFocalSpot`` equivalent (source_name='mps').

    Args:
        h_mat, v_mat: paths to ``mtf_h_mps.mat`` / ``mtf_v_mps.mat``.
        ratio: ``FocalSpotRatio`` from the simulation config (0.01).
    """

    def __init__(self, h_mat, v_mat, ratio=0.01):
        super().__init__()
        fh, mh = _load_curve(h_mat)
        fv, mv = _load_curve(v_mat)
        self.register_buffer("f_h", torch.from_numpy(fh))
        self.register_buffer("mtf_h", torch.from_numpy(mh))
        self.register_buffer("f_v", torch.from_numpy(fv))
        self.register_buffer("mtf_v", torch.from_numpy(mv))
        self.ratio = float(ratio)
        self._cache = {}

    def _interp(self, x, f, m):
        # x is a torch tensor; the curves are fixed and small, so do the
        # interpolation once and cache by (shape, dx, mag).
        return torch.from_numpy(
            np.interp(x.detach().cpu().numpy(), f.cpu().numpy(),
                      m.cpu().numpy())).to(x.device)

    def _filter(self, h, w, dx, mag):
        key = (h, w, round(float(dx), 12), round(float(mag), 12))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        dev = self.f_h.device
        d = torch.float64
        n1 = torch.arange(h, device=dev, dtype=d)
        n2 = torch.arange(w, device=dev, dtype=d)
        vk1 = (n1 - (h - 1) / 2.0) / (h * dx)   # rows, cycles / mm
        vk2 = (n2 - (w - 1) / 2.0) / (w * dx)   # cols
        scale = (float(mag) - 1.0) / float(mag) * self.ratio
        # MATLAB: meshgrid(vec_fy, vec_fx) -> rows are vec_fx (h), cols are
        # vec_fy (v); mtf_h is evaluated on rows and mtf_v on columns.
        mh = self._interp(vk1 * scale, self.f_h, self.mtf_h)
        mv = self._interp(vk2 * scale, self.f_v, self.mtf_v)
        filt = (mh[:, None] * mv[None, :]).to(dtype=d)
        self._cache[key] = filt
        return filt

    def forward(self, img, pixel_size, mag):
        """Apply the MTF to ``img`` (B,H,W).

        Args:
            img: (B,H,W) real tensor.
            pixel_size: detector pixel size in mm, scalar or (B,).
            mag: magnification ``SDD/SID``, scalar or (B,).
        """
        if img.dim() != 3:
            raise ValueError(f"img should be (B,H,W), got {tuple(img.shape)}")
        b, h, w = img.shape
        if not torch.is_tensor(pixel_size):
            pixel_size = torch.full((b,), float(pixel_size),
                                    device=img.device, dtype=img.dtype)
        if not torch.is_tensor(mag):
            mag = torch.full((b,), float(mag), device=img.device,
                             dtype=img.dtype)
        if pixel_size.numel() == 1:
            pixel_size = pixel_size.reshape(1).expand(b)
        if mag.numel() == 1:
            mag = mag.reshape(1).expand(b)

        out = torch.empty_like(img)
        # Group views with the same (dx, mag); in practice a batch contains
        # one or two heads, so this loop is short.
        keys = []
        for j in range(b):
            dx = float(pixel_size[j].item()) / float(mag[j].item())
            keys.append((round(dx, 12), round(float(mag[j].item()), 12)))
        groups = {}
        for j, key in enumerate(keys):
            groups.setdefault(key, []).append(j)

        for (dx, mg), idx in groups.items():
            idx_t = torch.tensor(idx, device=img.device, dtype=torch.long)
            sub = img.index_select(0, idx_t)
            mean = sub.mean(dim=(-2, -1), keepdim=True)
            vec = ((torch.arange(h, device=img.device, dtype=torch.float64)
                    + 1) - (1 + h) / 2) * dx
            vecw = ((torch.arange(w, device=img.device, dtype=torch.float64)
                     + 1) - (1 + w) / 2) * dx
            spec, vkx, vky = xufft((sub - mean).to(torch.complex128),
                                   vec, vecw, True)
            filt = self._filter(h, w, dx, mg).to(spec.device, spec.dtype)
            rec, _, _ = xufft(spec * filt, vkx, vky, False)
            out.index_copy_(0, idx_t, rec.real + mean)
        return out


class MeasuredPhysics(nn.Module):
    """Deterministic observation prediction ``F_NF(x)`` in normalized units.

    Args:
        clip_max: normalization scale (0.16 for varNF).
        pad: reflect padding before propagation (same as PhysConsistency).
        focal_spot: optional :class:`FocalSpotMTF`; if None, the observation
            is just the propagated post-log (focal spot disabled).
    """

    def __init__(self, clip_max, pad=8, focal_spot=None, corrector=None):
        super().__init__()
        self.clip_max = float(clip_max)
        self.pad = int(pad)
        self.focal_spot = focal_spot
        self.corrector = corrector

    def forward(self, x_norm, nf, pixel_size=None, mag=None):
        x = x_norm * self.clip_max
        p = min(self.pad, x.shape[-2] - 1, x.shape[-1] - 1)
        if p > 0:
            x = F.pad(x, (p, p, p, p), mode="reflect")
        y = phys_forward(x, nf)                       # (B,1,H,W) physical
        if self.corrector is not None:
            core = y[..., p:-p, p:-p] if p else y
            _, delta = self.corrector(x_norm, core.to(x_norm.dtype) / self.clip_max, nf)
            if p:
                delta = F.pad(delta, (p, p, p, p), mode="reflect")
            y = y + delta.to(y.dtype) * self.clip_max
        if self.focal_spot is not None:
            inten = torch.exp(-y[:, 0])
            if pixel_size is None or mag is None:
                raise ValueError("focal spot needs pixel_size and mag")
            inten = self.focal_spot(inten, pixel_size, mag)
            y = -torch.log(inten.clamp_min(1e-8)).unsqueeze(1)
        if p > 0:
            y = y[..., p:-p, p:-p]
        return y / self.clip_max


def data_term(pred, y):
    """Per-view ``0.5 * mean_pixels((pred-y)^2)``."""
    return 0.5 * (pred - y).pow(2).flatten(1).mean(1)
