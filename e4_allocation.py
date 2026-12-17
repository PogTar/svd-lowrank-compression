"""E4: rank allocation and layer sensitivity (paper Sec. 7.3).

(a) energy rule vs uniform ratio at the SAME parameter budget, for both methods;
(b) sensitivity: compress one layer at a time and record the accuracy drop;
(c) baseline: global magnitude pruning at the same number of kept weights.
"""
import copy

import numpy as np
import torch
import torch.nn.utils.prune as prune

from common import Results, evaluate, get_device, log, set_seed
from e3_compression import finetune, prepare
from lowrank import (breakeven_rank, compress_model, energy_ranks, factor_params, layer_matrix, rank_for_energy,
                     target_layers, uniform_ranks)


def match_rho(model, budget):
    """Uniform rho whose parameter count is closest to `budget`."""
    lo, hi, best = 0.005, 1.0, None
    for _ in range(40):
        mid = (lo + hi) / 2
        p = factor_params(model, uniform_ranks(model, mid))
        best = mid if best is None or abs(p - budget) < abs(factor_params(model, uniform_ranks(model, best)) - budget) else best
        lo, hi = (mid, hi) if p < budget else (lo, mid)
    return best


def main(cfg, args):
    device = get_device()
    alloc = Results("e4_allocation", ["model", "seed", "method", "tau", "allocation", "finetuned"], fresh=args.fresh)
    sens = Results("e4_sensitivity", ["model", "seed", "method", "layer"], fresh=args.fresh)
    prn = Results("e4_pruning", ["model", "seed", "rho", "finetuned"], fresh=args.fresh)
    for kind in ("mlp", "cnn"):
        for seed in cfg["seeds"]:
            hp, loaders, model, calib, held = prepare(kind, seed, cfg, device)
            base_acc = evaluate(model, loaders["test"], device)
            layers = target_layers(model)
            # (a) energy allocation vs uniform at equal budget
            for method in ("plain", "data_aware"):
                for tau in cfg["energy_taus"]:
                    if alloc.has(model=kind, seed=seed, method=method, tau=tau, allocation="uniform", finetuned=1):
                        continue
                    er = energy_ranks(model, tau, method, calib, cfg["lam_rel"])
                    er = {n: k for n, k in er.items()
                          if k < breakeven_rank(*layer_matrix(dict(layers)[n]).shape)}  # only layers that save
                    budget = factor_params(model, er)
                    rho = match_rho(model, budget)
                    for allocation, ranks in (("energy", er), ("uniform", uniform_ranks(model, rho))):
                        set_seed(seed)
                        cm = compress_model(model, ranks, method, calib, cfg["lam_rel"])
                        row = dict(model=kind, seed=seed, method=method, tau=tau, allocation=allocation,
                                   matched_rho=round(rho, 4), target_layer_params=factor_params(model, ranks),
                                   base_acc=round(base_acc, 3), ranks=ranks)
                        alloc.add(dict(row, finetuned=0, test_acc=round(evaluate(cm, loaders["test"], device), 3)))
                        finetune(kind, cm, cfg, loaders, device)
                        alloc.add(dict(row, finetuned=1, test_acc=round(evaluate(cm, loaders["test"], device), 3)))
                    log(f"E4a {kind} s{seed} {method} tau={tau}: budget {budget} params (uniform rho={rho:.3f})")
            # (b) layer sensitivity
            for method in ("plain", "data_aware"):
                for name, mod in layers:
                    if sens.has(model=kind, seed=seed, method=method, layer=name):
                        continue
                    W = layer_matrix(mod)
                    k = uniform_ranks(model, cfg["sensitivity_rho"])[name]
                    cm = compress_model(model, {name: k}, method, calib, cfg["lam_rel"])
                    acc = evaluate(cm, loaders["test"], device)
                    s = torch.linalg.svdvals(W).numpy()
                    sens.add(dict(model=kind, seed=seed, method=method, layer=name, m=W.shape[0], n=W.shape[1],
                                  rank=k, k90_trained=rank_for_energy(s, 0.9),
                                  k_star=round(breakeven_rank(*W.shape), 1),
                                  acc=round(acc, 3), drop=round(base_acc - acc, 3)))
            log(f"E4b {kind} s{seed}: sensitivity of {len(layers)} layers done")
            # (c) magnitude pruning at the parameter count of uniform rho
            for rho in (0.25, 0.5):
                if prn.has(model=kind, seed=seed, rho=rho, finetuned=1):
                    continue
                budget = factor_params(model, uniform_ranks(model, rho))
                pm = copy.deepcopy(model)
                params = [(m, "weight") for _, m in target_layers(pm)]
                total = sum(m.weight.numel() for m, _ in params)
                prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=1 - budget / total)
                row = dict(model=kind, seed=seed, rho=rho, kept_weights=budget, total_weights=total,
                           base_acc=round(base_acc, 3))
                prn.add(dict(row, finetuned=0, test_acc=round(evaluate(pm, loaders["test"], device), 3)))
                finetune(kind, pm, cfg, loaders, device)
                prn.add(dict(row, finetuned=1, test_acc=round(evaluate(pm, loaders["test"], device), 3)))
            log(f"E4c {kind} s{seed}: pruning baseline done")
