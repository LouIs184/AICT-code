"""Forward-operator residual correction (doc 19).

The analytic operator ``PhysConsistency`` maps a normalized absorption image
``x`` to a normalized propagation image ``p_low``.  It cannot exactly reproduce
the high-resolution simulation ``p_ref`` because the 500x500 (cropped to
256x496) input has lost sub-pixel information.  This module learns the
predictable part of that mismatch::

    p_low  = PhysConsistency(x, nf)
    p_corr = p_low + C_theta(x, p_low, nf)

Two parameterizations are supported:

* ``scale_mode="signal"`` (default): C predicts the correction relative to the
  per-sample propagation signal ``s = RMS(p_low - x)``.  This keeps every NF in
  the same loss scale.
* ``scale_mode="none"``: the literal doc-18 form, C predicts ``p_ref - p_low``
  in normalized units.

The correction network is used only inside the physics-consistency loss while
training a restoration model.  It is frozen there and is not part of the
inference path.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import ConvBnRelu2d, StackEncoder, StackDecoder
from .physics_prop import PhysConsistency


def rms(x, eps=1e-6):
    """Per-sample RMS over all non-batch dimensions."""
    return x.pow(2).flatten(1).mean(1).sqrt().clamp_min(eps)


class _CorrectorBase(nn.Module):
    """Shared input preparation and residual combination."""

    def __init__(self, scale_mode="signal", s_min=1e-2):
        super().__init__()
        if scale_mode not in ("signal", "none"):
            raise ValueError(
                f"scale_mode must be 'signal' or 'none', got {scale_mode!r}")
        self.scale_mode = scale_mode
        self.s_min = float(s_min)
        if self.s_min <= 0:
            raise ValueError(f"s_min must be positive, got {self.s_min}")

        # Filled from the training list before training; saved in state_dict.
        self.register_buffer("nf_log_mean", torch.tensor(0.0))
        self.register_buffer("nf_log_std", torch.tensor(1.0))

    def set_nf_stats(self, mean, std):
        """Set the log-NF normalization statistics (in place, keeps device)."""
        std = max(float(std), 1e-6)
        self.nf_log_mean.fill_(float(mean))
        self.nf_log_std.fill_(std)

    def _prepare(self, x, p_low, nf):
        if x.shape != p_low.shape:
            raise ValueError(
                f"x and p_low must have the same shape, got {tuple(x.shape)} "
                f"and {tuple(p_low.shape)}")
        if nf is None:
            raise ValueError("nf is required for operator correction")

        # ``PhysConsistency`` computes in float64; the corrector runs in the
        # restoration model's dtype (float32), so cast before concatenating.
        p_low = p_low.to(device=x.device, dtype=x.dtype)

        if self.scale_mode == "signal":
            # Do NOT detach s: when the corrector is used inside a restoration
            # model, s depends on the prediction x, and the physical operator
            # gradient must include ds/dx.  During correction pretraining x and
            # p_low are data without grad, so this costs nothing there.
            s = rms(p_low - x).view(-1, 1, 1, 1).clamp_min(self.s_min)
            base = (p_low - x) / s
        else:
            s = 1.0
            base = p_low

        nf = nf.reshape(-1, 1, 1, 1).to(device=x.device, dtype=x.dtype)
        nf_map = ((nf.log() - self.nf_log_mean) / self.nf_log_std).expand(
            -1, 1, x.shape[-2], x.shape[-1])
        return torch.cat([x, base, nf_map], dim=1), s

    def forward(self, x, p_low, nf):
        """Return ``(p_corr, r_pred)``.

        ``r_pred`` is in normalized units (same units as ``p_low``); for
        ``scale_mode="signal"`` it already includes the per-sample scale.
        """
        inp, s = self._prepare(x, p_low, nf)
        r = self._net(inp) * s
        return p_low + r, r

    def _net(self, inp):
        raise NotImplementedError


class CorrectionUNet2d(_CorrectorBase):
    """Three-scale U-Net conditioned on the normalized log Fresnel number."""

    def __init__(self, widths=(16, 32, 64), scale_mode="signal", s_min=1e-2):
        super().__init__(scale_mode=scale_mode, s_min=s_min)
        widths = tuple(int(w) for w in widths)
        if len(widths) != 3:
            raise ValueError(f"widths must have 3 entries, got {widths}")
        w1, w2, w3 = widths

        self.begin = ConvBnRelu2d(3, w1, kernel_size=3, is_bn=False)
        self.down1 = StackEncoder(w1, w2)
        self.down2 = StackEncoder(w2, w3)
        self.center = nn.Sequential(
            ConvBnRelu2d(w3, w3 * 2, kernel_size=3),
            ConvBnRelu2d(w3 * 2, w3 * 2, kernel_size=3),
        )
        self.up2 = StackDecoder(w3 * 2, w3)
        self.up1 = StackDecoder(w3, w2)
        self.end = ConvBnRelu2d(w2, 1, kernel_size=1,
                                is_bn=False, is_relu=False)

        # Near-zero output: at init p_corr ~= p_low.
        nn.init.normal_(self.end.conv.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.end.conv.bias, 0.0)

    def _net(self, inp):
        c0 = self.begin(inp)
        c1, d1 = self.down1(c0)
        c2, d2 = self.down2(d1)
        u = self.up2(self.center(d2), c2)
        u = self.up1(u, c1)
        return self.end(u)


class ShallowCorrector(_CorrectorBase):
    """Small local baseline; receptive field 7 px."""

    def __init__(self, channels=32, scale_mode="signal", s_min=1e-2):
        super().__init__(scale_mode=scale_mode, s_min=s_min)
        channels = int(channels)
        self.body = nn.Sequential(
            ConvBnRelu2d(3, channels, kernel_size=3),
            ConvBnRelu2d(channels, channels, kernel_size=3),
            ConvBnRelu2d(channels, channels, kernel_size=3),
        )
        self.end = ConvBnRelu2d(channels, 1, kernel_size=1,
                                is_bn=False, is_relu=False)
        nn.init.normal_(self.end.conv.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.end.conv.bias, 0.0)

    def _net(self, inp):
        return self.end(self.body(inp))


def build_corrector(kind="unet3", widths=(16, 32, 64), channels=32,
                    scale_mode="signal", s_min=1e-2):
    """Build a corrector from checkpoint metadata."""
    if kind == "unet3":
        return CorrectionUNet2d(widths=widths, scale_mode=scale_mode,
                                 s_min=s_min)
    if kind == "cnn":
        return ShallowCorrector(channels=channels, scale_mode=scale_mode,
                                s_min=s_min)
    raise ValueError(f"unknown corrector kind: {kind!r}")


def build_corrector_from_checkpoint(path, device="cpu"):
    """Load a frozen correction network from a ``train_correction.py`` checkpoint."""
    ckpt = torch.load(path, map_location="cpu")
    arch = ckpt.get("arch")
    if not isinstance(arch, dict):
        raise ValueError(
            f"{path} has no 'arch' metadata; expected a checkpoint from "
            "scripts/train_correction.py")
    model = build_corrector(**arch)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class CorrectedPhysics(nn.Module):
    """``PhysConsistency`` plus a frozen correction network.

    ``forward`` returns ``(p_corr, p_low)`` in normalized units.  Gradients
    flow to the input ``x`` (needed for the restoration model), but not to the
    corrector parameters.
    """

    def __init__(self, base: PhysConsistency, corrector: nn.Module):
        super().__init__()
        self.base = base
        self.corrector = corrector
        self.corrector.eval()
        for p in self.corrector.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):
        # Keep the frozen corrector in eval mode (BatchNorm running stats).
        super().train(mode)
        self.corrector.eval()
        return self

    def forward(self, x, nf):
        p_low = self.base(x, nf)
        p_corr, _ = self.corrector(x, p_low, nf)
        return p_corr, p_low
