"""E0: sanity checks of the theory and of the code (paper Thm 2.2, Thm 4.1, Cor 4.2).

Every check must pass before the other experiments are trusted.
"""
import numpy as np
import torch
import torch.nn as nn

from common import get_device, log, write_rows
from lowrank import (LowRankConv2d, collect_moments, compress_model, factorize_data_aware,
                     factorize_plain, layer_matrix, target_layers)


def _check(rows, name, value, target, tol):
    ok = abs(value - target) <= tol * max(1.0, abs(target))
    rows.append(dict(check=name, value=f"{value:.6g}", target=f"{target:.6g}", passed=ok))
    log(f"  {'PASS' if ok else 'FAIL'}  {name}: {value:.6g} (target {target:.6g})")
    return ok


def main(cfg, args):
    torch.manual_seed(0)
    rows = []
    dt = torch.float64

    # 1. Eckart-Young-Mirsky: errors of the truncated SVD
    A = torch.randn(40, 30, dtype=dt)
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    k = 7
    Ak = (U[:, :k] * S[:k]) @ Vh[:k]
    _check(rows, "EYM Frobenius ||A-A_k||_F^2 = sum_{i>k} s_i^2",
           float(torch.linalg.norm(A - Ak) ** 2), float((S[k:] ** 2).sum()), 1e-9)
    _check(rows, "EYM spectral ||A-A_k||_2 = s_{k+1}", float(torch.linalg.matrix_norm(A - Ak, 2)), float(S[k]), 1e-9)
    L, R, _ = factorize_plain(A, k)
    _check(rows, "balanced factors reproduce A_k", float(torch.linalg.norm(L @ R - Ak)), 0.0, 1e-9)

    # 2. Theorem 4.1 on anisotropic inputs
    n, m, N = 48, 64, 2000
    W = torch.randn(m, n, dtype=dt)
    X = (torch.randn(n, n, dtype=dt) * torch.linspace(3, 0.05, n, dtype=dt)) @ torch.randn(n, N, dtype=dt)
    C = X @ X.T
    k = 8
    Lp, Rp, _ = factorize_plain(W, k)
    Ld, Rd, Sd = factorize_data_aware(W, C, k, lam_rel=0.0)
    err = lambda L, R: float(torch.linalg.norm((W - L @ R) @ X))
    e_plain, e_da = err(Lp, Rp), err(Ld, Rd)
    _check(rows, "Thm 4.1 data-aware error equals prediction", e_da, float(torch.sqrt((Sd[k:] ** 2).sum())), 1e-7)
    rows.append(dict(check="Thm 4.1 data-aware beats plain", value=f"{e_da:.6g}", target=f"< {e_plain:.6g}",
                     passed=e_da < e_plain))
    log(f"  {'PASS' if e_da < e_plain else 'FAIL'}  data-aware error {e_da:.1f} < plain {e_plain:.1f}")

    # 3. Corollary 4.2: W = I gives the PCA projector
    D = 10
    Xc = torch.randn(D, D, dtype=dt) @ torch.randn(D, 500, dtype=dt)
    Xc = Xc - Xc.mean(1, keepdim=True)
    lam, Q = torch.linalg.eigh(Xc @ Xc.T)
    B = Q[:, -3:]
    Li, Ri, _ = factorize_data_aware(torch.eye(D, dtype=dt), Xc @ Xc.T, 3, lam_rel=0.0)
    _check(rows, "Cor 4.2 data-aware(W=I) = PCA projector BB^T", float(torch.linalg.norm(Li @ Ri - B @ B.T)), 0.0, 1e-8)

    # 4. Full-rank compression of a network leaves its outputs unchanged (both methods)
    device = get_device()
    net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 24, 3, padding=1), nn.ReLU(),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(24, 32), nn.ReLU(), nn.Linear(32, 10)).to(device)
    x = torch.randn(64, 3, 12, 12, device=device)
    loader = [(x, None)]
    layers = target_layers(net)
    mom, _ = collect_moments(net, layers, loader, device, positions_per_image=1000)
    full = {nm: min(layer_matrix(md).shape) for nm, md in layers}
    with torch.no_grad():
        ref = net(x)
        for method in ("plain", "data_aware"):
            out = compress_model(net, full, method, mom, lam_rel=1e-8)(x)
            _check(rows, f"full-rank {method} network = original (max abs diff)",
                   float((out - ref).abs().max()), 0.0, 1e-3)

    # 5. conv moments: ||M X||^2 from C matches the direct computation on all patches
    conv = net[0]
    mom_all, _ = collect_moments(net, [("0", conv)], loader, device, positions_per_image=10 ** 6)
    P = torch.nn.functional.unfold(x, 3, padding=1).permute(0, 2, 1).reshape(-1, 27).double().cpu()
    _check(rows, "conv second moment equals unfolded patches",
           float(torch.linalg.norm(mom_all["0"] - P.T @ P) / torch.linalg.norm(P.T @ P)), 0.0, 1e-5)

    write_rows("e0_sanity", rows)
    n_fail = sum(not r["passed"] for r in rows)
    if n_fail:
        raise SystemExit(f"E0: {n_fail} sanity check(s) failed - fix before running other experiments.")
    log(f"E0: all {len(rows)} checks passed.")
