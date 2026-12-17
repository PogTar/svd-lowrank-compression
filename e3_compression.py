"""E3: accuracy versus compression ratio for plain and data-aware SVD, with and without a short
fine-tune (paper Fig. results-2, Table 1). E3b: sensitivity of data-aware SVD to the damping lambda.

Every target layer gets the same ratio rho, i.e. rank k = floor(rho * mn/(m+n)).
"""
import time

from common import (Results, count_macs, count_params, evaluate, get_device, get_loaders, load_trained, log,
                    make_optimizer, set_seed, train)
from lowrank import collect_moments, compress_model, factor_params, target_layers, uniform_ranks


def finetune(kind, model, cfg, loaders, device):
    hp = cfg[kind]
    ep = cfg["ft_epochs"][kind]
    opt, sched = make_optimizer(kind, model, hp, lr=cfg["ft_lr"][kind], epochs=ep,
                                steps_per_epoch=len(loaders["train"]))
    return train(model, loaders["train"], ep, opt, sched, device)


def prepare(kind, seed, cfg, device):
    hp = cfg[kind]
    loaders = get_loaders(hp["dataset"], hp["batch_size"], cfg["num_workers"], cfg["calib_samples"],
                          cfg["heldout_samples"], seed)
    model = load_trained(kind, hp["dataset"], seed, device)
    layers = target_layers(model)
    calib, _ = collect_moments(model, layers, loaders["calib"], device, cfg["conv_positions_per_image"], seed)
    held, _ = collect_moments(model, layers, loaders["heldout"], device, cfg["conv_positions_per_image"], seed + 99)
    return hp, loaders, model, calib, held


def main(cfg, args):
    device = get_device()
    res = Results("e3_compression", ["model", "seed", "method", "rho", "finetuned"], fresh=args.fresh)
    lres = Results("e3_layer_errors", ["model", "seed", "method", "rho", "layer"], fresh=args.fresh)
    lam_res = Results("e3b_lambda", ["model", "seed", "lam_rel"], fresh=args.fresh)
    for kind in ("mlp", "cnn"):
        for seed in cfg["seeds"]:
            hp, loaders, model, calib, held = prepare(kind, seed, cfg, device)
            base_acc = evaluate(model, loaders["test"], device)
            base_params = count_params(model)
            base_macs = count_macs(model, hp["dataset"], device)
            for method in ("plain", "data_aware"):
                for rho in cfg["rhos"]:
                    if res.has(model=kind, seed=seed, method=method, rho=rho, finetuned=1):
                        continue
                    set_seed(seed)
                    ranks = uniform_ranks(model, rho)
                    t0 = time.time()
                    cm, errs = compress_model(model, ranks, method, calib, cfg["lam_rel"], heldout=held)
                    secs = time.time() - t0
                    common = dict(model=kind, seed=seed, method=method, rho=rho, base_acc=round(base_acc, 3),
                                  params=count_params(cm), base_params=base_params,
                                  target_layer_params=factor_params(model, ranks),
                                  macs=count_macs(cm, hp["dataset"], device), base_macs=base_macs,
                                  ranks=ranks, compress_seconds=round(secs, 2))
                    acc0 = evaluate(cm, loaders["test"], device)
                    res.add(dict(common, finetuned=0, test_acc=round(acc0, 3)))
                    for layer, e in errs.items():
                        lres.add(dict(model=kind, seed=seed, method=method, rho=rho, layer=layer,
                                      rank=ranks[layer], rel_output_error=round(e, 5)))
                    finetune(kind, cm, cfg, loaders, device)
                    acc1 = evaluate(cm, loaders["test"], device)
                    res.add(dict(common, finetuned=1, test_acc=round(acc1, 3)))
                    log(f"E3 {kind} s{seed} {method:>10} rho={rho:.1f}: {acc0:6.2f}% -> {acc1:6.2f}% after FT "
                        f"(base {base_acc:.2f}%)")
            # E3b: damping sensitivity at one ratio, no fine-tuning
            for lam in cfg["lam_sweep"]:
                if lam_res.has(model=kind, seed=seed, lam_rel=lam):
                    continue
                ranks = uniform_ranks(model, cfg["lam_sweep_rho"])
                cm = compress_model(model, ranks, "data_aware", calib, lam)
                acc = evaluate(cm, loaders["test"], device)
                lam_res.add(dict(model=kind, seed=seed, lam_rel=lam, rho=cfg["lam_sweep_rho"], test_acc=round(acc, 3)))
                log(f"E3b {kind} s{seed} lambda_rel={lam:g}: {acc:.2f}%")
