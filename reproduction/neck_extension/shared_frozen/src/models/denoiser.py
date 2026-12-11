"""Gaussian denoiser for projection-domain PnP (GPT doc 25).

The PnP first round trains a standalone absorption-projection denoiser and
then freezes it inside the physics iteration.  Design choices from doc 25:

* input is two channels ``[v, sigma_map]`` where ``v`` is the noisy
  normalized projection and ``sigma_map`` is a constant image filled with the
  requested noise strength (same units as the normalized projection);
* the U-Net backbone itself uses ``residual_output=False``; the wrapper adds
  the *image* channel skip ``v + UNet(...)`` so the sigma plane never leaks
  into the output;
* the last conv is zero-initialised, so the untrained denoiser is exactly the
  identity ``D(v, sigma) = v`` -- this is what the smoke test checks.
"""
import torch
import torch.nn as nn

from .unet import UNet2d


class SigmaDenoiser(nn.Module):
    """``v + UNet2d(concat(v, sigma_map))`` with a single-channel skip.

    Args:
        model_chl: U-Net width (32 matches the B-group recovery U-Net).
        zero_init_last: zero-initialise the output conv so ``D`` starts as
            the identity map.
    """

    def __init__(self, model_chl=32, zero_init_last=True):
        super().__init__()
        self.model_chl = int(model_chl)
        self.zero_init_last = bool(zero_init_last)
        self.backbone = UNet2d(in_chl=2, out_chl=1, model_chl=self.model_chl,
                               residual_output=False,
                               output_activation="none")
        if self.zero_init_last:
            conv = self.backbone.end[0].conv
            nn.init.zeros_(conv.weight)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

    def forward(self, v, sigma):
        """Denoise ``v`` (B,1,H,W).

        Args:
            v: noisy normalized projection, ``(B,1,H,W)``.
            sigma: noise strength, scalar, ``(B,)`` or ``(B,1,1,1)``.
        """
        if v.dim() != 4 or v.shape[1] != 1:
            raise ValueError(f"v should be (B,1,H,W), got {tuple(v.shape)}")
        b = v.size(0)
        if not torch.is_tensor(sigma):
            sigma = torch.full((b,), float(sigma), device=v.device,
                               dtype=v.dtype)
        sigma = sigma.reshape(-1)
        if sigma.numel() == 1:
            sigma = sigma.expand(b)
        if sigma.numel() != b:
            raise ValueError(
                f"sigma has {sigma.numel()} values for batch {b}")
        smap = sigma.view(-1, 1, 1, 1).expand_as(v)
        return v + self.backbone(torch.cat([v, smap], dim=1))


def sigma_map(v, sigma):
    """Constant ``sigma`` plane broadcast to ``v``'s shape (helper)."""
    if not torch.is_tensor(sigma):
        sigma = torch.full((v.size(0),), float(sigma), device=v.device,
                           dtype=v.dtype)
    return sigma.reshape(-1, 1, 1, 1).expand_as(v)
