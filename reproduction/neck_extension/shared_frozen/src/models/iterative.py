"""Small update network and unrolled physics loop (doc 23).

The network sees four channels at every step::

    x_k, s, +g_k / sigma_g, normalized log(NF)

and predicts an additive absorption correction.  The update is
``x_{k+1} = x_k + CNN(...)``.  The observation gradient ``g_k`` is detached:
the data term is only a feature provider, never a second-order objective.

Sign convention: the feature channel is ``+g / sigma_g`` (matching the
original checkpoints and doc 23).  Since the CNN predicts the correction,
this is not gradient ascent; a sign flip is absorbed by the learned weights.
Diagnostics that talk about the descent direction still use ``-g``.
"""
import torch
import torch.nn as nn

from .observation import data_term


class IterativeCNN(nn.Module):
    """5x3x3 CNN, ``in_chl -> C -> C -> C -> C -> 1`` with zero-init head."""

    def __init__(self, in_chl=4, channels=32, zero_init_last=True):
        super().__init__()
        c = int(channels)
        self.in_chl = int(in_chl)
        self.channels = c
        self.body = nn.Sequential(
            nn.Conv2d(self.in_chl, c, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(c, 1, 3, padding=1)
        self._init_weights(zero_init_last)

    def _init_weights(self, zero_init_last):
        for m in self.body:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.kaiming_normal_(self.head.weight, nonlinearity="linear")
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)
        if zero_init_last:
            nn.init.zeros_(self.head.weight)
            if self.head.bias is not None:
                nn.init.zeros_(self.head.bias)

    def forward(self, feat):
        return self.head(self.body(feat))


def make_feature(x, s, g_scaled, log_nf_feat):
    """Concatenate the four input channels.

    ``g_scaled`` is already divided by the training-set global gradient RMS.
    ``log_nf_feat`` is a scalar per sample, broadcast to the image shape.
    """
    if log_nf_feat.dim() == 1:
        log_nf_feat = log_nf_feat.view(-1, 1, 1, 1)
    return torch.cat([x, s, g_scaled, log_nf_feat.expand_as(x)], dim=1)


def physics_grad(x, obs, nf, pixel_size, mag, y):
    """``g = grad_x 0.5*mean((F_NF(x)-y)^2)``, detached."""
    xd = x.detach().clone().requires_grad_(True)
    f = obs(xd, nf, pixel_size, mag)
    d = data_term(f, y)
    g, = torch.autograd.grad(d.sum(), xd, create_graph=False)
    return g.detach()


def run_unroll(cnn, obs, x0, s, g0, nf, pixel_size, mag, y,
               log_nf_feat, grad_rms, steps=1, grad_mode="real",
               post_step=None):
    """Run one or more unrolled steps.

    Args:
        post_step: optional callable applied to ``x`` after **every** update,
            i.e. ``x = post_step(x + cnn(...))``.  Used to insert a frozen
            denoiser into each round (Deepseek doc 26); the next step's
            observation gradient is computed at the post-processed ``x``.

    Returns:
        xs: list of length ``steps+1`` (starts with ``x0``)
        gs: list of length ``steps`` (gradients used at each step)
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if grad_mode not in ("real", "zero"):
        raise ValueError(f"unknown grad_mode: {grad_mode}")

    scale = max(float(grad_rms), 1e-12)
    xs = [x0]
    gs = []
    x = x0
    for k in range(steps):
        if k == 0:
            g = g0
        else:
            # Compute g_k at the current prediction, but do not backpropagate
            # through it.  x itself keeps the graph of the previous CNN steps.
            g = physics_grad(x, obs, nf, pixel_size, mag, y)
        gs.append(g)
        g_feat = g / scale if grad_mode == "real" else torch.zeros_like(g)
        feat = make_feature(x, s, g_feat, log_nf_feat)
        x = x + cnn(feat)
        if post_step is not None:
            x = post_step(x)
        xs.append(x)
    return xs, gs
