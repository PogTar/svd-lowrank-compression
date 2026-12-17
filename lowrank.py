"""Low-rank layer compression: plain truncated SVD and data-aware SVD (paper Sections 3-4).

Notation follows the paper: a layer is W (m x n); its compressed form is W' = L R with
L (m x k) and R (k x n). For a conv layer, W is the kernel reshaped to C_out x (C_in*h*w),
which matches the patch order of torch.nn.functional.unfold.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- layers
class LowRankLinear(nn.Module):
    """x -> L(R x) + b. R reads k input directions, L writes them to the output (paper Fig. 4)."""

    def __init__(self, L, R, bias):
        super().__init__()
        m, k = L.shape
        n = R.shape[1]
        self.R = nn.Linear(n, k, bias=False)
        self.L = nn.Linear(k, m, bias=bias is not None)
        self.R.weight.data.copy_(R)
        self.L.weight.data.copy_(L)
        if bias is not None:
            self.L.bias.data.copy_(bias)

    def forward(self, x):
        return self.L(self.R(x))


class LowRankConv2d(nn.Module):
    """h x w conv with k output channels (R), then a 1x1 conv back to C_out channels (L) (paper Fig. 5)."""

    def __init__(self, conv, L, R):
        super().__init__()
        k = R.shape[0]
        self.R = nn.Conv2d(conv.in_channels, k, conv.kernel_size, stride=conv.stride,
                           padding=conv.padding, dilation=conv.dilation, bias=False)
        self.L = nn.Conv2d(k, conv.out_channels, 1, bias=conv.bias is not None)
        self.R.weight.data.copy_(R.view(k, conv.in_channels, *conv.kernel_size))
        self.L.weight.data.copy_(L.view(conv.out_channels, k, 1, 1))
        if conv.bias is not None:
            self.L.bias.data.copy_(conv.bias.data)

    def forward(self, x):
        return self.L(self.R(x))


# ----------------------------------------------------------------------------- matrices
def layer_matrix(module):
    """The weight of a Linear or Conv2d layer as an m x n matrix (float64, CPU)."""
    w = module.weight.detach().double().cpu()
    return w.reshape(w.shape[0], -1)


def target_layers(model):
    """All Linear/Conv2d layers except the final classifier (paper Sec. 6)."""
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
    return layers[:-1]


def breakeven_rank(m, n):
    return m * n / (m + n)


def rank_for_rho(m, n, rho):
    """Rank k whose factorisation uses a fraction rho of the original parameters: k(m+n) = rho*m*n."""
    return int(max(1, min(min(m, n), np.floor(rho * breakeven_rank(m, n)))))


def energy(s):
    s2 = np.asarray(s, dtype=np.float64) ** 2
    return np.cumsum(s2) / s2.sum()


def rank_for_energy(s, tau):
    return int(np.searchsorted(energy(s), tau) + 1)


# ----------------------------------------------------------------------------- factorisations
def damped(C, lam_rel):
    n = C.shape[0]
    lam = lam_rel * torch.trace(C) / n
    return C + lam * torch.eye(n, dtype=C.dtype)


def factorize_plain(W, k):
    """Truncated SVD W_k = (U_k S_k^1/2)(S_k^1/2 V_k^T). The balanced split of S_k gives both
    factors the same scale, which helps fine-tuning; the product is unchanged."""
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    r = S[:k].sqrt()
    return U[:, :k] * r, r[:, None] * Vh[:k], S


def factorize_data_aware(W, C, k, lam_rel):
    """Algorithm 1: minimise ||(W - W')X||_F over rank-k W', given C = X X^T.
    K = cholesky(C + lam I), SVD of W K, then R = (S_k^1/2 V_k^T) K^{-1} via a triangular solve."""
    K = torch.linalg.cholesky(damped(C, lam_rel))
    U, S, Vh = torch.linalg.svd(W @ K, full_matrices=False)
    r = S[:k].sqrt()
    L = U[:, :k] * r
    R = torch.linalg.solve_triangular(K, r[:, None] * Vh[:k], upper=False, left=False)  # solves R K = B
    # L and R are correct as a product but badly scaled (K^{-1} shrinks R, L grows), which makes
    # fine-tuning diverge. Re-split the same rank-k product W* = L R with its own SVD so both
    # factors have equal scale, as in plain SVD. W* itself is unchanged.
    Lb, Rb, _ = factorize_plain(L @ R, k)
    return Lb, Rb, S


def factorize(W, k, method, C=None, lam_rel=1e-4):
    if method == "plain":
        return factorize_plain(W, k)
    if method == "data_aware":
        return factorize_data_aware(W, C, k, lam_rel)
    raise ValueError(method)


def output_rel_error(W, Wc, C):
    """||(W - Wc) X||_F / ||W X||_F computed from C = X X^T via ||M X||_F^2 = tr(M C M^T)."""
    D = W - Wc
    num = torch.einsum("ij,jk,ik->", D, C, D)
    den = torch.einsum("ij,jk,ik->", W, C, W)
    return float(torch.sqrt(num.clamp_min(0) / den))


# ----------------------------------------------------------------------------- second moments
@torch.no_grad()
def collect_moments(model, layers, loader, device, positions_per_image=64, seed=0):
    """C = sum_n x_n x_n^T of each layer's *input*, from a forward pass of the original model.
    Conv inputs are unfolded into patches; a random subset of positions per image keeps it cheap.
    Returns {name: C (float64, CPU)} and the number of vectors used."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    acc, count, hooks = {}, {}, []

    def make_hook(name, mod):
        def hook(m, inp, out):
            x = inp[0].float()
            if isinstance(mod, nn.Conv2d):
                P = F.unfold(x, mod.kernel_size, dilation=mod.dilation, padding=mod.padding, stride=mod.stride)
                B, n, Lpos = P.shape
                take = min(positions_per_image, Lpos)
                idx = torch.stack([torch.randperm(Lpos, generator=g)[:take] for _ in range(B)]).to(P.device)
                P = torch.gather(P, 2, idx[:, None, :].expand(B, n, take))
                x = P.permute(0, 2, 1).reshape(-1, n)
            else:
                x = x.reshape(-1, x.shape[-1])
            c = (x.T @ x).double().cpu()
            acc[name] = acc.get(name, 0) + c
            count[name] = count.get(name, 0) + x.shape[0]
        return hook

    for name, mod in layers:
        hooks.append(mod.register_forward_hook(make_hook(name, mod)))
    model.eval()
    for x, _ in loader:
        model(x.to(device))
    for h in hooks:
        h.remove()
    return acc, count


# ----------------------------------------------------------------------------- model surgery
def _set_module(model, name, new):
    parent = model
    parts = name.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new)


def compress_model(model, ranks, method, moments=None, lam_rel=1e-4, heldout=None):
    """Return a compressed copy of `model`. `ranks` maps layer name -> k (layers not listed stay).
    If `heldout` moments are given, also returns the per-layer relative output error."""
    new = copy.deepcopy(model)
    mods = dict(new.named_modules())
    errors = {}
    for name, k in ranks.items():
        mod = mods[name]
        W = layer_matrix(mod)
        C = moments[name] if moments is not None else None
        L, R, _ = factorize(W, k, method, C, lam_rel)
        if heldout is not None:
            errors[name] = output_rel_error(W, L @ R, heldout[name])
        dev, dt = mod.weight.device, mod.weight.dtype
        L, R = L.to(dev, dt), R.to(dev, dt)
        if isinstance(mod, nn.Linear):
            bias = mod.bias.data if mod.bias is not None else None
            repl = LowRankLinear(L, R, bias)
        else:
            repl = LowRankConv2d(mod, L, R)
        _set_module(new, name, repl.to(dev))
    return (new, errors) if heldout is not None else new


def uniform_ranks(model, rho):
    return {n: rank_for_rho(*layer_matrix(m).shape, rho) for n, m in target_layers(model)}


def spectrum(W, method="plain", C=None, lam_rel=1e-4):
    """Singular values that each method truncates: of W (plain) or of W K (data-aware)."""
    if method == "plain":
        return torch.linalg.svdvals(W).numpy()
    K = torch.linalg.cholesky(damped(C, lam_rel))
    return torch.linalg.svdvals(W @ K).numpy()


def energy_ranks(model, tau, method="plain", moments=None, lam_rel=1e-4):
    out = {}
    for n, m in target_layers(model):
        W = layer_matrix(m)
        s = spectrum(W, method, moments[n] if moments is not None else None, lam_rel)
        out[n] = min(rank_for_energy(s, tau), min(W.shape))
    return out


def factor_params(model, ranks):
    """Parameter count of the target layers after compression with `ranks` (weights only)."""
    total = 0
    for n, m in target_layers(model):
        a, b = layer_matrix(m).shape
        total += ranks[n] * (a + b) if n in ranks else a * b
    return total
