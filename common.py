"""Shared utilities: paths, seeding, data, models, training, evaluation, result files."""
import csv
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
_SUFFIX = "_quick" if os.environ.get("SVD_QUICK") == "1" else ""   # quick tests never touch real results
CKPT = ROOT / f"checkpoints{_SUFFIX}"
RESULTS = ROOT / f"results{_SUFFIX}"
FIGS = ROOT / f"figures_results{_SUFFIX}"
for _p in (DATA, CKPT, RESULTS, FIGS):
    _p.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------- basics
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device):
    """Mixed precision on GPU (bf16 on RTX 30xx and newer), plain float32 on CPU."""
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dtype)
    return nullcontext()


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# ----------------------------------------------------------------------------- data
def _digits_tensors():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0 - 0.5) / 0.5
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    t = lambda a: torch.tensor(a, dtype=torch.float32).view(-1, 1, 8, 8)
    return (TensorDataset(t(Xtr), torch.tensor(ytr)), TensorDataset(t(Xte), torch.tensor(yte)),
            TensorDataset(t(Xtr), torch.tensor(ytr)))


def get_datasets(name):
    """Returns (train with augmentation, test, train without augmentation)."""
    if name == "digits":
        return _digits_tensors()
    import torchvision
    import torchvision.transforms as T
    if name == "fashion":
        tf = T.Compose([T.ToTensor(), T.Normalize((0.2860,), (0.3530,))])
        tr = torchvision.datasets.FashionMNIST(DATA, train=True, download=True, transform=tf)
        te = torchvision.datasets.FashionMNIST(DATA, train=False, download=True, transform=tf)
        return tr, te, tr
    if name == "cifar10":
        norm = T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        tf_train = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), norm])
        tf_test = T.Compose([T.ToTensor(), norm])
        tr = torchvision.datasets.CIFAR10(DATA, train=True, download=True, transform=tf_train)
        te = torchvision.datasets.CIFAR10(DATA, train=False, download=True, transform=tf_test)
        tr_plain = torchvision.datasets.CIFAR10(DATA, train=True, download=True, transform=tf_test)
        return tr, te, tr_plain
    raise ValueError(name)


def get_loaders(name, batch_size, num_workers, calib_samples, heldout_samples, seed=0):
    """Train/test loaders plus two disjoint subsets of the (non-augmented) training set:
    one to estimate X X^T for data-aware SVD, one to measure per-layer output error."""
    tr, te, tr_plain = get_datasets(name)
    g = torch.Generator().manual_seed(1234 + seed)
    perm = torch.randperm(len(tr_plain), generator=g).tolist()
    calib = Subset(tr_plain, perm[:calib_samples])
    held = Subset(tr_plain, perm[calib_samples:calib_samples + heldout_samples])
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=num_workers > 0)
    return dict(
        train=DataLoader(tr, batch_size=batch_size, shuffle=True, drop_last=False, **kw),
        test=DataLoader(te, batch_size=512, shuffle=False, **kw),
        calib=DataLoader(calib, batch_size=256, shuffle=False, num_workers=0),
        heldout=DataLoader(held, batch_size=256, shuffle=False, num_workers=0),
    )


def input_spec(dataset):
    return {"digits": (1, 8), "fashion": (1, 28), "cifar10": (3, 32)}[dataset]


# ----------------------------------------------------------------------------- models
class MLP(nn.Module):
    """784 -> 512 -> 256 -> 10 (64 -> 512 -> 256 -> 10 on digits)."""

    def __init__(self, in_dim, hidden=(512, 256), n_classes=10):
        super().__init__()
        dims = [in_dim, *hidden]
        layers = [nn.Flatten()]
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(inplace=True)]
        layers += [nn.Linear(dims[-1], n_classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SmallCNN(nn.Module):
    """VGG-style: 3 blocks of two 3x3 convs (64, 128, 256 channels) + BatchNorm + ReLU, max-pool
    after each block, global average pooling, then Linear(256, 256) and the classifier."""

    def __init__(self, in_ch, n_classes=10, widths=(64, 128, 256)):
        super().__init__()
        layers, c = [], in_ch
        for w in widths:
            for _ in range(2):
                layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
                c = w
            layers += [nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(c, 256), nn.ReLU(inplace=True), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(kind, dataset):
    ch, size = input_spec(dataset)
    if kind == "mlp":
        return MLP(ch * size * size)
    if kind == "cnn":
        return SmallCNN(ch)
    raise ValueError(kind)


# ----------------------------------------------------------------------------- train / eval
def make_optimizer(kind, model, hp, lr=None, epochs=None, steps_per_epoch=1):
    lr = lr if lr is not None else hp["lr"]
    epochs = epochs if epochs is not None else hp["epochs"]
    if kind == "mlp":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = None
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=hp["momentum"], nesterov=True,
                              weight_decay=hp["weight_decay"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * steps_per_epoch),
                                                    pct_start=0.15)
    return opt, sched


def train(model, loader, epochs, opt, sched, device):
    model.train()
    for ep in range(epochs):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast(device):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(device):
            pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


def count_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def count_macs(model, dataset, device):
    """Multiply-accumulates of all Linear and Conv2d layers for one input (BatchNorm etc. ignored)."""
    ch, size = input_spec(dataset)
    macs = [0]

    def hook(m, inp, out):
        if isinstance(m, nn.Linear):
            macs[0] += m.in_features * m.out_features
        elif isinstance(m, nn.Conv2d):
            k = m.kernel_size[0] * m.kernel_size[1] * m.in_channels // m.groups
            macs[0] += k * m.out_channels * out.shape[-1] * out.shape[-2]

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
    was_training = model.training
    model.eval()
    model(torch.zeros(1, ch, size, size, device=device))
    model.train(was_training)
    for h in hs:
        h.remove()
    return macs[0]


# ----------------------------------------------------------------------------- checkpoints
def ckpt_path(kind, seed, tag):
    return CKPT / f"{kind}_seed{seed}_{tag}.pt"


def load_trained(kind, dataset, seed, device, tag="trained"):
    model = build_model(kind, dataset).to(device)
    model.load_state_dict(torch.load(ckpt_path(kind, seed, tag), map_location=device))
    model.eval()
    return model


# ----------------------------------------------------------------------------- results
class Results:
    """Append-only CSV writer that can skip rows already written (resume after a crash)."""

    def __init__(self, name, key_fields, fresh=False):
        self.path = RESULTS / f"{name}.csv"
        self.key_fields = key_fields
        if fresh and self.path.exists():
            self.path.unlink()
        self.done = set()
        if self.path.exists():
            with open(self.path, newline="") as f:
                for row in csv.DictReader(f):
                    self.done.add(tuple(str(row[k]) for k in key_fields))

    def has(self, **key):
        return tuple(str(key[k]) for k in self.key_fields) in self.done

    def add(self, row):
        row = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in row.items()}
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)
        self.done.add(tuple(str(row[k]) for k in self.key_fields))


def write_rows(name, rows):
    """Overwrite a small CSV in one go."""
    path = RESULTS / f"{name}.csv"
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
