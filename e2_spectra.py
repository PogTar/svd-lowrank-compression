"""E2: singular value spectra of every layer (paper Fig. results-1).

For each layer we save the spectra of
  trained : the trained weight W
  init    : the weight at initialisation W_0
  update  : the learned update Delta W = W - W_0   (paper eq. 1)
  random  : a Gaussian matrix of the same shape
  inputs  : singular values of the layer's input data X (square roots of eig(X X^T))
and a summary with the rank needed for 80/90/95/99% energy and the break-even rank k*.
"""
import numpy as np
import torch

from common import get_device, get_loaders, load_trained, log, write_rows
from lowrank import breakeven_rank, collect_moments, energy, layer_matrix, rank_for_energy, target_layers


def main(cfg, args):
    device = get_device()
    long_rows, summary = [], []
    for kind in ("mlp", "cnn"):
        hp = cfg[kind]
        for seed in cfg["seeds"]:
            trained = load_trained(kind, hp["dataset"], seed, device)
            init = load_trained(kind, hp["dataset"], seed, device, tag="init")
            loaders = get_loaders(hp["dataset"], hp["batch_size"], 0, cfg["calib_samples"],
                                  cfg["heldout_samples"], seed)
            layers = target_layers(trained)
            mom, cnt = collect_moments(trained, layers, loaders["calib"], device, cfg["conv_positions_per_image"], seed)
            init_mods = dict(init.named_modules())
            g = torch.Generator().manual_seed(seed)
            for name, mod in layers:
                W = layer_matrix(mod)
                W0 = layer_matrix(init_mods[name])
                m, n = W.shape
                eig = torch.linalg.eigvalsh(mom[name]).flip(0).clamp_min(0).sqrt()
                spectra = {
                    "trained": torch.linalg.svdvals(W),
                    "init": torch.linalg.svdvals(W0),
                    "update": torch.linalg.svdvals(W - W0),
                    "random": torch.linalg.svdvals(torch.randn(m, n, generator=g, dtype=torch.float64)),
                    "inputs": eig,
                }
                for kname, s in spectra.items():
                    s = s.numpy()
                    for i, v in enumerate(s):
                        long_rows.append(dict(model=kind, seed=seed, layer=name, kind=kname, i=i + 1,
                                              sigma=f"{v:.6e}", sigma_rel=f"{v / s[0]:.6e}"))
                    summary.append(dict(model=kind, seed=seed, layer=name, m=m, n=n, kind=kname,
                                        k_star=round(breakeven_rank(m, n), 1), full_rank=min(m, n),
                                        k80=rank_for_energy(s, 0.80), k90=rank_for_energy(s, 0.90),
                                        k95=rank_for_energy(s, 0.95), k99=rank_for_energy(s, 0.99),
                                        rel_update_norm=round(float(torch.linalg.norm(W - W0) / torch.linalg.norm(W0)), 4)))
            log(f"E2 {kind} seed {seed}: spectra for {len(layers)} layers")
    write_rows("e2_spectra", long_rows)
    write_rows("e2_spectra_summary", summary)
    for r in summary:
        if r["seed"] == cfg["seeds"][0] and r["kind"] in ("trained", "update"):
            log(f"  {r['model']} {r['layer']:>12} {r['kind']:>7}: k90={r['k90']:>4}  k*={r['k_star']}")
