"""Six shared first-order learned updates with frozen denoising at 3 and 6."""
import math
import torch
from torch import nn
from .iterative import physics_grad


class LearnedPnPUpdate(nn.Module):
    def __init__(self, channels=32, max_step=0.064, initial_step=0.016):
        super().__init__()
        self.channels = int(channels)
        self.max_step = float(max_step)
        self.initial_step = float(initial_step)
        layers = []
        for cin in (4, self.channels, self.channels, self.channels):
            layers.extend([nn.Conv2d(cin, self.channels, 3, padding=1),
                           nn.ReLU(inplace=False)])
        self.body = nn.Sequential(*layers)
        self.image_head = nn.Conv2d(self.channels, 1, 3, padding=1)
        self.step_head = nn.Linear(self.channels, 1)
        for m in self.body:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.image_head.weight)
        nn.init.zeros_(self.image_head.bias)
        nn.init.zeros_(self.step_head.weight)
        ratio = initial_step / max_step
        nn.init.constant_(self.step_head.bias, math.log(ratio / (1-ratio)))

    def forward(self, x, s, grad_feature, log_nf):
        nfmap = log_nf.reshape(-1, 1, 1, 1).expand_as(x)
        features = self.body(torch.cat([x, s, grad_feature, nfmap], dim=1))
        correction = self.image_head(features)
        step = self.max_step * torch.sigmoid(self.step_head(features.mean((-2, -1))))
        return correction, step.reshape(-1, 1, 1, 1)


def learned_pnp_unroll(model, denoiser, obs, x0, s, y, nf, pixel_size,
                       mag, log_nf, mode='real', sigma=0.0005, g0=None,
                       return_trace=False):
    """g is detached; image path including both denoisers stays differentiable.

    A valid cached g0 is equivalent to recalculating at the fixed B initial
    estimate. Every subsequent real-mode gradient is computed at current x,
    including the first denoised estimate. Zero mode never calls physics.
    """
    if mode not in ('real', 'zero'):
        raise ValueError(mode)
    x = x0
    states = [x]
    trace = []
    for k in range(6):
        if mode == 'real':
            if k == 0 and g0 is not None:
                g = g0.detach()
            else:
                with torch.enable_grad():
                    g = physics_grad(x, obs, nf, pixel_size, mag, y)
            if not torch.isfinite(g).all():
                raise FloatingPointError(f'nonfinite physical gradient at step {k+1}')
            rms = g.square().mean((-2, -1), keepdim=True).sqrt().clamp_min(1e-12)
            norm = g.flatten(1).norm(dim=1).reshape(-1, 1, 1, 1).clamp_min(1e-12)
            feature, direction = g / rms, g / norm
        else:
            g = torch.zeros_like(x)
            feature, direction = g, g
        correction, alpha = model(x, s, feature, log_nf)
        u = x - alpha * direction + correction
        x = denoiser(u, sigma) if k in (2, 5) else u
        states.append(x)
        if return_trace:
            trace.append({'step': k+1, 'input': states[-2], 'gradient': g,
                          'physical_output': u, 'output': x, 'alpha': alpha,
                          'denoised': k in (2, 5)})
    return states, trace
