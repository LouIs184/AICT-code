#!/usr/bin/env python3
"""Finite-difference check of the corrected-operator gradient (doc 19).

This check needs no dataset or trained checkpoint.  It builds a random
``CorrectionUNet2d`` (with a deliberately non-zero output head), a random
absorption image, computes ``p_low = PhysConsistency(x, nf)`` and
``p_corr = p_low + s * C(x, p_low, nf)``, then compares the autograd directional
derivative of a scalar loss against a central finite difference along the same
random direction.

The point is to verify that ``s = RMS(p_low - x)`` participates in the
derivative (it must when the corrector is used inside a restoration model).

Example::

    python scripts/check_corrector_grad.py --size 64 --eps 0.01
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.operator_correction import CorrectionUNet2d
from src.models.physics_prop import PhysConsistency


def _loss(p_corr, weight):
    return (p_corr * weight).mean()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--eps", type=float, default=1e-6,
                    help="Central-difference step (float64 check)")
    ap.add_argument("--tol", type=float, default=1e-2,
                    help="Fail if max relative error exceeds this")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu")
    size = int(args.size)
    batch = int(args.batch)

    # Distinct NF values exercise different signal scales.
    nf_all = torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=torch.float64,
                          device=device)[:batch]
    x_all = torch.rand(batch, 1, size, size, device=device,
                       dtype=torch.float64) * 0.5
    weight = torch.randn(batch, 1, size, size, device=device,
                         dtype=torch.float64)

    base = PhysConsistency(0.16, pad=8).to(device).eval()
    model = CorrectionUNet2d(widths=(8, 16, 32), scale_mode="signal",
                             s_min=1e-2).to(device).eval()
    # Near-zero init would make the s-dependent term too small to test;
    # give the output head a non-trivial scale.
    torch.nn.init.normal_(model.end.conv.weight, mean=0.0, std=0.2)
    torch.nn.init.constant_(model.end.conv.bias, 0.05)
    # Double precision: float32 central differences are dominated by rounding
    # and ReLU kinks at the small steps needed for this check.
    model = model.double()

    print(f"device={device} size={size} batch={batch} eps={args.eps}")
    rows = []
    for j in range(batch):
        x0 = x_all[j:j + 1]
        nf0 = nf_all[j:j + 1]
        w0 = weight[j:j + 1]

        xg = x0.clone().requires_grad_(True)
        p_low = base(xg, nf0)
        p_corr, _ = model(xg, p_low, nf0)
        loss = _loss(p_corr, w0)
        grad, = torch.autograd.grad(loss, xg)

        v = torch.randn_like(x0)
        v = v / v.norm().clamp_min(1e-12)
        autograd_deriv = float((grad * v).sum().item())

        with torch.no_grad():
            lp = float(_loss(model(
                x0 + args.eps * v, base(x0 + args.eps * v, nf0), nf0)[0], w0).item())
            lm = float(_loss(model(
                x0 - args.eps * v, base(x0 - args.eps * v, nf0), nf0)[0], w0).item())
        fd = (lp - lm) / (2.0 * args.eps)
        rel = abs(autograd_deriv - fd) / max(abs(fd), 1e-9)

        rows.append((j, float(nf0.item()), autograd_deriv, fd, rel,
                     float(p_corr.abs().mean().item())))
        print(f"view {j}  nf={float(nf0.item()):.3f}  "
              f"autograd={autograd_deriv:.6e}  finite_diff={fd:.6e}  "
              f"rel_err={rel:.3e}  mean|p_corr|={rows[-1][5]:.3e}")

    max_rel = max(r[4] for r in rows)
    print(f"max relative error: {max_rel:.3e}  (tolerance {args.tol:.1e})")
    if max_rel > args.tol:
        sys.exit("FAIL: autograd and finite differences disagree")
    print("PASS: corrected-operator gradient matches finite differences")


if __name__ == "__main__":
    main()
