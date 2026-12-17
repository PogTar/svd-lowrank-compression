"""E1: train the baseline MLP (Fashion-MNIST) and CNN (CIFAR-10). Saves the weights at
initialisation (W_0, needed for Delta W in E2) and after training."""
import time

import torch

from common import (Results, build_model, ckpt_path, count_macs, count_params, evaluate, get_device,
                    get_loaders, log, make_optimizer, set_seed, train)


def main(cfg, args):
    device = get_device()
    res = Results("e1_baselines", ["model", "seed"], fresh=args.fresh)
    for kind in ("mlp", "cnn"):
        hp = cfg[kind]
        for seed in cfg["seeds"]:
            if res.has(model=kind, seed=seed) and ckpt_path(kind, seed, "trained").exists():
                log(f"E1 {kind} seed {seed}: already done, skipping")
                continue
            set_seed(seed)
            loaders = get_loaders(hp["dataset"], hp["batch_size"], cfg["num_workers"],
                                  cfg["calib_samples"], cfg["heldout_samples"], seed)
            model = build_model(kind, hp["dataset"]).to(device)
            torch.save(model.state_dict(), ckpt_path(kind, seed, "init"))
            opt, sched = make_optimizer(kind, model, hp, steps_per_epoch=len(loaders["train"]))
            t0 = time.time()
            log(f"E1 {kind} seed {seed}: training {hp['epochs']} epochs on {hp['dataset']} ({device})")
            train(model, loaders["train"], hp["epochs"], opt, sched, device)
            secs = time.time() - t0
            acc = evaluate(model, loaders["test"], device)
            torch.save(model.state_dict(), ckpt_path(kind, seed, "trained"))
            log(f"E1 {kind} seed {seed}: test accuracy {acc:.2f}% ({secs:.0f}s)")
            res.add(dict(model=kind, seed=seed, dataset=hp["dataset"], test_acc=round(acc, 3),
                         params=count_params(model), macs=count_macs(model, hp["dataset"], device),
                         epochs=hp["epochs"], train_seconds=round(secs, 1), device=str(device)))
