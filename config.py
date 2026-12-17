"""Experiment settings. FULL is used for the paper; QUICK is a few-minute smoke test on CPU.

Change values here rather than inside the experiment files, so every run is reproducible.
"""

FULL = dict(
    seeds=[0, 1, 2],
    num_workers=4,
    # --- E1 baselines -------------------------------------------------------
    mlp=dict(dataset="fashion", epochs=15, batch_size=128, lr=1e-3),
    cnn=dict(dataset="cifar10", epochs=40, batch_size=128, lr=0.05, momentum=0.9, weight_decay=5e-4),
    # --- compression (E3, E4) ------------------------------------------------
    calib_samples=1024,          # inputs used to estimate X X^T (Algorithm 1)
    heldout_samples=1024,        # separate inputs used to measure per-layer output error
    conv_positions_per_image=64, # random patch positions per image when collecting conv moments
    lam_rel=1e-4,                # damping: lambda = lam_rel * tr(XX^T) / n
    rhos=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    ft_epochs=dict(mlp=2, cnn=4),
    ft_lr=dict(mlp=1e-4, cnn=0.005),
    energy_taus=[0.80, 0.90, 0.95, 0.99],
    sensitivity_rho=0.25,
    lam_sweep=[1e-6, 1e-4, 1e-2, 1.0],   # E3b: sensitivity to the damping constant
    lam_sweep_rho=0.3,
    # --- E5 LoRA ---------------------------------------------------------------
    lora=dict(model_name="distilbert-base-uncased", max_len=64, batch_size=32, epochs=2,
              full_lr=2e-5, lora_lr=5e-4, ranks=[1, 2, 4, 8, 16], seeds=[0, 1, 2],
              calib_sentences=512, train_subset=None),
    # --- E6 latency --------------------------------------------------------------
    latency=dict(rhos=[0.25, 0.5], batch_sizes=[1, 128], warmup=50, repeats=300),
)

QUICK = dict(
    seeds=[0],
    num_workers=0,
    mlp=dict(dataset="digits", epochs=3, batch_size=64, lr=1e-3),
    cnn=dict(dataset="digits", epochs=3, batch_size=64, lr=0.05, momentum=0.9, weight_decay=5e-4),
    calib_samples=256,
    heldout_samples=256,
    conv_positions_per_image=16,
    lam_rel=1e-4,
    rhos=[0.2, 0.5, 0.8],
    ft_epochs=dict(mlp=1, cnn=1),
    ft_lr=dict(mlp=1e-4, cnn=0.005),
    energy_taus=[0.9, 0.99],
    sensitivity_rho=0.25,
    lam_sweep=[1e-4, 1.0],
    lam_sweep_rho=0.5,
    lora=dict(model_name="tiny-random", max_len=16, batch_size=16, epochs=1,
              full_lr=1e-3, lora_lr=5e-3, ranks=[1, 4], seeds=[0],
              calib_sentences=64, train_subset=512),
    latency=dict(rhos=[0.5], batch_sizes=[1, 32], warmup=3, repeats=10),
)
