#!/usr/bin/env python3
"""Shared pieces of the projection-domain PnP experiment (GPT doc 25).

Used by ``calib_noise_sigma.py``, ``train_denoiser.py``,
``eval_denoiser.py`` and ``run_pnp.py`` so that the flat-region / high-pass
statistics and the Gauss-Newton data step are defined in exactly one place.

The GN code is reused from the doc-23 diagnostics:
``_jvp`` / ``_make_jt`` / ``_cg`` from ``diag_iterative_gn`` and the radial
band masks from ``diag_iterative_bands``.
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diag_iterative_gn import _jvp, _make_jt, _cg
from diag_iterative_bands import _band_masks, _filter_residual
from diag_iterative_targets import _build_model, _forward, _edge_mask

from src.config import load_config
from src.models import FocalSpotMTF, MeasuredPhysics
from src.utils.io_utils import load_model


# ---------------------------------------------------------------------------
# Noise-scale statistics (flat region + high-pass residual)
# ---------------------------------------------------------------------------


def highpass(r, k=3):
    """Remove low frequencies: ``r - mean_filter(r)`` (odd ``k``)."""
    return r - F.avg_pool2d(r, k, stride=1, padding=k // 2)


def flat_mask(gt, percentile=30.0):
    """Pixels whose gradient magnitude is below ``percentile`` percent.

    The mask is computed per view from the *clean* GT, so it is fixed for a
    given view and independent of the prediction being measured.
    """
    gx = F.pad(gt[..., :, 1:] - gt[..., :, :-1], (0, 1))
    gy = F.pad(gt[..., 1:, :] - gt[..., :-1, :], (0, 0, 0, 1))
    mag = (gx.pow(2) + gy.pow(2)).sqrt()
    q = torch.quantile(mag.flatten(1), percentile / 100.0, dim=1)
    return mag <= q.view(-1, 1, 1, 1)


def flat_highpass_rms(pred, gt, percentile=30.0, k=3):
    """RMS of the high-pass residual over flat pixels (per view)."""
    m = flat_mask(gt, percentile).to(pred.dtype)
    hp = highpass(pred - gt, k)
    return (((hp.pow(2) * m).flatten(1).sum(1)
             / m.flatten(1).sum(1).clamp_min(1)).sqrt())


def mad_sigma(values):
    """Robust Gaussian scale ``1.4826 * MAD`` of a 1-D tensor."""
    med = values.median()
    return float(1.4826 * (values - med).abs().median())


def absorption_metrics(pred, gt, flat_percentile=30.0):
    """Per-view absorption metrics in the normalized domain.

    Returns a dict of ``(B,)`` tensors: ``l1``, ``rmse``, ``psnr``, ``edge``
    (top-10% gradient pixels) and ``flat_hp`` (flat-region high-pass RMS).
    """
    l1 = (pred - gt).abs().flatten(1).mean(1)
    mse = (pred - gt).pow(2).flatten(1).mean(1)
    rmse = mse.sqrt()
    psnr = -10.0 * torch.log10(mse + 1e-8)
    m = _edge_mask(gt).to(pred.dtype)
    d = (pred - gt).pow(2)
    edge = ((d * m).flatten(1).sum(1)
            / m.flatten(1).sum(1).clamp_min(1)).sqrt()
    flat = flat_highpass_rms(pred, gt, flat_percentile)
    return {"l1": l1, "rmse": rmse, "psnr": psnr, "edge": edge,
            "flat_hp": flat}


# ---------------------------------------------------------------------------
# Observation operator / recovery model
# ---------------------------------------------------------------------------


def build_observation(oc, clip_max, device):
    """Build :class:`MeasuredPhysics` from an ``ObservationConfig``."""
    fs = None
    if oc.use_focal_spot:
        fs = FocalSpotMTF(oc.mtf_h, oc.mtf_v,
                          ratio=oc.focal_ratio).to(device).double()
    return MeasuredPhysics(float(clip_max), int(oc.pad),
                           focal_spot=fs).to(device).eval()


def load_recovery(config_path, checkpoint, device):
    """Load the frozen B-group recovery U-Net (``x0 = B(s)``)."""
    cfg = load_config(config_path)
    model = _build_model(cfg.model)
    ckpt = torch.load(checkpoint, map_location="cpu")
    model = load_model(model, ckpt).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg


def recovery_forward(model, s, mc):
    with torch.no_grad():
        return _forward(model, s, mc)


def build_denoiser(checkpoint, device):
    """Load the frozen PnP denoiser; returns ``(model, checkpoint dict)``."""
    from src.models import SigmaDenoiser

    ckpt = torch.load(checkpoint, map_location="cpu")
    arch = ckpt.get("arch", {})
    model = SigmaDenoiser(model_chl=int(arch.get("model_chl", 32)),
                          zero_init_last=bool(
                              arch.get("zero_init_last", True))).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


# ---------------------------------------------------------------------------
# Data step (damped Gauss-Newton / plain gradient / mid band)
# ---------------------------------------------------------------------------


def make_band_masks(pnp_cfg, h, w, device):
    return _band_masks(h, w, pnp_cfg.band_f_lo, pnp_cfg.band_f_hi,
                       pnp_cfg.band_tau, device=device)


def gn_direction(obs, x, target, nf, a, mag, kind="gn", damping_rel=1e-3,
                 cg_iters=10, band=None, masks=None, seed=1234):
    """Return ``(direction, g, lam)`` for one data step at ``x``.

    * ``kind='gn'``    -- ``-(J^T J + lam I)^-1 J^T r`` via CG;
    * ``kind='plain'`` -- ``-J^T r`` (``lam=0``).

    ``band`` (low/mid/high/full) optionally filters the propagation residual
    before backpropagation, reusing the doc-23 band definition.
    """
    f, jt = _make_jt(obs, x, nf, a, mag)
    r = (f.detach() - target).detach()
    if band and band != "full":
        r = _filter_residual(r, masks[band])
    g = jt(r).detach()
    if kind == "plain":
        return -g, g, 0.0
    if kind != "gn":
        raise ValueError(f"unknown data step: {kind}")

    # Hutchinson estimate of the mean eigenvalue of J^T J.
    gen = torch.Generator(device=x.device)
    gen.manual_seed(int(seed))
    scale = 0.0
    for _ in range(2):
        v = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
        vn = v.flatten().norm().clamp_min(1e-12)
        jv = _jvp(lambda z: obs(z, nf, a, mag), x, v)
        scale += float(jv.flatten().pow(2).sum() / (vn * vn))
    scale = max(scale / 2.0, 1e-12)
    lam = float(damping_rel) * scale

    def matvec(v):
        # Damping is applied exactly once here; ``_cg`` is a plain solver.
        return jt(_jvp(lambda z: obs(z, nf, a, mag), x, v)) + lam * v

    direction = _cg(-g, matvec, int(cg_iters))
    return direction, g, lam


def anchored_objective(z, x, target, obs, nf, a, mag, lam):
    """``0.5*mean((F(z)-target)^2) + 0.5*lam*mean((z-x)^2)`` (mean form).

    Both terms use a pixel mean so they have the same normalization as the
    data term in the CG system; ``lam`` is a heuristic damping, not a
    statistically calibrated prior.
    """
    f = obs(z, nf, a, mag)
    d = 0.5 * (f - target).pow(2).mean()
    if lam > 0:
        d = d + 0.5 * lam * (z - x).pow(2).mean()
    return float(d)


def line_search(x, direction, target, obs, nf, a, mag, grid, lam=0.0):
    """Pick an absolute step on ``grid`` (which should contain 0).

    Returns ``(step, obj_before, obj_after, z_new, zero_step)``.  A zero step
    means the data step was rejected.
    """
    dn = direction.flatten().norm().clamp_min(1e-12)
    obj0 = anchored_objective(x, x, target, obs, nf, a, mag, lam)
    best_s, best_obj, best_z = 0.0, obj0, x
    for s in grid:
        if s <= 0:
            continue
        zc = x + (float(s) / dn) * direction
        obj = anchored_objective(zc, x, target, obs, nf, a, mag, lam)
        if obj < best_obj:
            best_s, best_obj, best_z = float(s), obj, zc
    return best_s, obj0, best_obj, best_z, best_s == 0.0
