"""E5: LoRA versus full fine-tuning, and the rank structure of the full update (paper Sec. 5).

  * full fine-tuning and LoRA (r in cfg ranks) of DistilBERT on SST-2, accuracy for each seed;
  * spectrum and energy E_r of Delta W_full = W_ft - W_0 for every q_lin / v_lin matrix;
  * the data-aware version: singular values of Delta W_full K, with K K^T = X X^T (paper Sec. 4);
  * subspace overlap phi(r) = ||U_r^T Q_B||_F^2 / r between LoRA's B and Delta W_full (random ~ r/m).

Quick mode uses a tiny randomly initialised DistilBERT and synthetic sentences (no download).
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from common import Results, autocast, get_device, log, set_seed, write_rows
from lowrank import damped, energy

TARGETS = ("q_lin", "v_lin")


# ----------------------------------------------------------------------------- data & model
def local_model_dir(name):
    """data/models/<name> (e.g. data/models/distilbert-base-uncased), if it holds a config.json."""
    from common import DATA
    folder = DATA / "models" / name.split("/")[-1]
    return folder if (folder / "config.json").exists() else None


def from_hub(cls, name, **kw):
    """Load model or tokenizer files without the Hub where possible (it rate-limits with HTTP 429).

    Tries, in order: a manually downloaded folder data/models/<name> (config.json, tokenizer.json,
    tokenizer_config.json, vocab.txt, model.safetensors); the Hugging Face cache; the Hub.
    """
    folder = local_model_dir(name)
    if folder is not None:
        return cls.from_pretrained(folder, local_files_only=True, **kw)
    try:
        return cls.from_pretrained(name, local_files_only=True, **kw)
    except OSError:
        return cls.from_pretrained(name, **kw)


def load_base(lcfg, seed):
    from transformers import AutoModelForSequenceClassification, DistilBertConfig, DistilBertForSequenceClassification
    set_seed(seed)
    if lcfg["model_name"] == "tiny-random":
        torch.manual_seed(12345)  # the same "pretrained" weights for every seed
        conf = DistilBertConfig(vocab_size=1000, dim=64, n_layers=2, n_heads=2, hidden_dim=128,
                                max_position_embeddings=64, num_labels=2)
        model = DistilBertForSequenceClassification(conf)
        set_seed(seed)
        return model
    return from_hub(AutoModelForSequenceClassification, lcfg["model_name"], num_labels=2)


def load_data(lcfg):
    L = lcfg["max_len"]
    if lcfg["model_name"] == "tiny-random":
        g = torch.Generator().manual_seed(0)

        def make(n):
            ids = torch.randint(1, 1000, (n, L), generator=g)
            mask = torch.ones_like(ids)
            y = ((ids < 500).sum(1) > L // 2).long()
            return TensorDataset(ids, mask, y)
        return make(lcfg["train_subset"] or 2048), make(256)
    from transformers import AutoTokenizer
    tok = from_hub(AutoTokenizer, lcfg["model_name"])
    data = load_sst2()

    def enc(split, limit=None):
        sents, labels = data[split]
        if limit:
            sents, labels = sents[:limit], labels[:limit]
        t = tok(sents, padding="max_length", truncation=True, max_length=L, return_tensors="pt")
        return TensorDataset(t["input_ids"], t["attention_mask"], torch.tensor(labels))
    return enc("train", lcfg["train_subset"]), enc("validation")


SST2_ZIP = "https://dl.fbaipublicfiles.com/glue/data/SST-2.zip"   # the original GLUE release


def _read_tsv(path):
    """GLUE SST-2 TSV: header 'sentence<TAB>label'; sentences contain quotes, so no CSV quoting."""
    sents, labels = [], []
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                sent, label = line.rsplit("\t", 1)
                sents.append(sent)
                labels.append(int(label))
    return sents, labels


def load_sst2():
    """SST-2 as {"train"|"validation": (sentences, labels)}, in the order of the GLUE files.

    Tries, in order: data/SST-2/*.tsv; downloading the original GLUE zip into data/;
    the Hugging Face Hub. The first two never touch the Hub, so they work while it rate-limits (HTTP 429).
    """
    from common import DATA
    folder = DATA / "SST-2"
    if not (folder / "train.tsv").exists():
        try:
            import io, urllib.request, zipfile
            log(f"E5: downloading SST-2 from {SST2_ZIP}")
            with urllib.request.urlopen(SST2_ZIP, timeout=60) as r:
                zipfile.ZipFile(io.BytesIO(r.read())).extractall(DATA)
        except Exception as e:
            log(f"E5: GLUE zip unavailable ({e}); falling back to the Hugging Face Hub")
    if (folder / "train.tsv").exists():
        return {"train": _read_tsv(folder / "train.tsv"), "validation": _read_tsv(folder / "dev.tsv")}
    from datasets import load_dataset
    try:
        ds = load_dataset("nyu-mll/glue", "sst2")   # current home of GLUE on the Hugging Face Hub
    except Exception:
        ds = load_dataset("glue", "sst2")
    return {k: (list(ds[k]["sentence"]), list(ds[k]["label"])) for k in ("train", "validation")}


def target_modules(model):
    return {n: m for n, m in model.named_modules() if n.split(".")[-1] in TARGETS and hasattr(m, "weight")}


# ----------------------------------------------------------------------------- train / eval
def run_training(model, train_ds, lcfg, lr, device, seed, tag=""):
    """Train; every lcfg["log_every"] steps (default 200) log step, epoch, mean loss and time left."""
    from transformers import get_linear_schedule_with_warmup
    set_seed(seed)
    loader = DataLoader(train_ds, batch_size=lcfg["batch_size"], shuffle=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total = lcfg["epochs"] * len(loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    every = lcfg.get("log_every", 200)
    step, loss_sum, t0 = 0, torch.zeros((), device=device), time.time()
    model.train()
    for epoch in range(lcfg["epochs"]):
        for ids, mask, y in loader:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            with autocast(device):
                loss = F.cross_entropy(model(input_ids=ids, attention_mask=mask).logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            loss_sum += loss.detach()   # no .item() here: keeps the GPU from syncing every step
            if step % every == 0 or step == total:
                n = every if step % every == 0 else step % every
                el = time.time() - t0
                log(f"  {tag} epoch {epoch + 1}/{lcfg['epochs']} step {step}/{total} "
                    f"({100 * step / total:.0f}%) loss {loss_sum.item() / n:.4f} | "
                    f"{el / 60:.1f} min elapsed, ~{el / step * (total - step) / 60:.1f} min left")
                loss_sum.zero_()
    return model


@torch.no_grad()
def accuracy(model, ds, device):
    model.eval()
    correct = 0
    for ids, mask, y in DataLoader(ds, batch_size=128):
        with autocast(device):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        correct += (logits.argmax(1).cpu() == y).sum().item()
    return 100.0 * correct / len(ds)


@torch.no_grad()
def input_moments(model, ds, n_sent, device):
    """X X^T of the hidden states entering each q_lin / v_lin, padding tokens excluded."""
    mods = target_modules(model)
    acc, state, hooks = {}, {}, []
    for name, mod in mods.items():
        def hook(m, inp, out, name=name):
            x = inp[0].float()
            x = x[state["mask"].bool()]
            acc[name] = acc.get(name, 0) + (x.T @ x).double().cpu()
        hooks.append(mod.register_forward_hook(hook))
    model.eval()
    sub = torch.utils.data.Subset(ds, range(min(n_sent, len(ds))))
    for ids, mask, _ in DataLoader(sub, batch_size=64):
        state["mask"] = mask.to(device)
        model(input_ids=ids.to(device), attention_mask=mask.to(device))
    for h in hooks:
        h.remove()
    return acc


# ----------------------------------------------------------------------------- main
def main(cfg, args):
    from peft import LoraConfig, get_peft_model
    device = get_device()
    lcfg = cfg["lora"]
    train_ds, val_ds = load_data(lcfg)
    res = Results("e5_lora_accuracy", ["method", "r", "seed"], fresh=args.fresh)
    log(f"E5: {len(train_ds)} training / {len(val_ds)} validation sentences, model {lcfg['model_name']}")

    W0, Wft, moments = {}, {}, None
    for seed in lcfg["seeds"]:
        # ---------------- full fine-tuning
        base = load_base(lcfg, seed).to(device)
        if seed == lcfg["seeds"][0]:
            W0 = {n: m.weight.detach().double().cpu().clone() for n, m in target_modules(base).items()}
            moments = input_moments(base, train_ds, lcfg["calib_sentences"], device)
        if not res.has(method="full", r=0, seed=seed) or seed == lcfg["seeds"][0]:
            t0 = time.time()
            run_training(base, train_ds, lcfg, lcfg["full_lr"], device, seed, tag=f"full seed {seed}")
            acc = accuracy(base, val_ds, device)
            if not res.has(method="full", r=0, seed=seed):
                res.add(dict(method="full", r=0, seed=seed, val_acc=round(acc, 3),
                             trainable_params=sum(p.numel() for p in base.parameters()),
                             seconds=round(time.time() - t0, 1)))
            log(f"E5 full fine-tuning seed {seed}: {acc:.2f}%")
            if seed == lcfg["seeds"][0]:
                Wft = {n: m.weight.detach().double().cpu().clone() for n, m in target_modules(base).items()}
        del base

        # ---------------- LoRA
        for r in lcfg["ranks"]:
            if res.has(method="lora", r=r, seed=seed) and seed != lcfg["seeds"][0]:
                continue
            model = load_base(lcfg, seed)
            conf = LoraConfig(r=r, lora_alpha=2 * r, target_modules=list(TARGETS), lora_dropout=0.0,
                              bias="none", modules_to_save=["pre_classifier", "classifier"])
            model = get_peft_model(model, conf).to(device)
            n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
            t0 = time.time()
            run_training(model, train_ds, lcfg, lcfg["lora_lr"], device, seed, tag=f"LoRA r={r} seed {seed}")
            acc = accuracy(model, val_ds, device)
            if not res.has(method="lora", r=r, seed=seed):
                res.add(dict(method="lora", r=r, seed=seed, val_acc=round(acc, 3), trainable_params=n_train,
                             seconds=round(time.time() - t0, 1)))
            log(f"E5 LoRA r={r} seed {seed}: {acc:.2f}% ({n_train} trainable parameters)")
            if seed == lcfg["seeds"][0]:
                analyse_lora(model, r, W0, Wft, moments, cfg)
            del model

    # ---------------- spectra of Delta W_full (plain and data-aware)
    spec_rows, energy_rows = [], []
    for name in W0:
        D = Wft[name] - W0[name]
        m = D.shape[0]
        K = torch.linalg.cholesky(damped(moments[name], cfg["lam_rel"]))
        s_plain = torch.linalg.svdvals(D).numpy()
        s_da = torch.linalg.svdvals(D @ K).numpy()
        for kind, s in (("plain", s_plain), ("data_aware", s_da)):
            for i, v in enumerate(s):
                spec_rows.append(dict(layer=short(name), kind=kind, i=i + 1, sigma=f"{v:.6e}"))
        Ep, Ed = energy(s_plain), energy(s_da)
        for r in sorted(set(lcfg["ranks"]) | {32, 64}):
            if r <= len(Ep):
                energy_rows.append(dict(layer=short(name), r=r, energy_plain=round(float(Ep[r - 1]), 5),
                                        energy_data_aware=round(float(Ed[r - 1]), 5),
                                        rel_norm_update=round(float(torch.linalg.norm(D) / torch.linalg.norm(W0[name])), 5)))
    write_rows("e5_deltaW_spectra", spec_rows)
    write_rows("e5_deltaW_energy", energy_rows)
    log("E5: Delta W spectra and energies written")


OVERLAP_ROWS = []


def short(name):
    p = name.split(".")
    return f"L{p[p.index('layer') + 1]}.{p[-1]}" if "layer" in p else name


def analyse_lora(model, r, W0, Wft, moments, cfg):
    """phi(r) between LoRA's B and the top-r left singular vectors of Delta W_full."""
    for name, mod in model.named_modules():
        if not hasattr(mod, "lora_B") or name.split(".")[-1] not in TARGETS:
            continue
        base_name = name.replace("base_model.model.", "")
        B = mod.lora_B["default"].weight.detach().double().cpu()
        Q, _ = torch.linalg.qr(B)
        U = torch.linalg.svd(Wft[base_name] - W0[base_name], full_matrices=False)[0][:, :r]
        phi = float(torch.linalg.norm(U.T @ Q) ** 2 / r)
        OVERLAP_ROWS.append(dict(layer=short(base_name), r=r, phi=round(phi, 5),
                                 phi_random=round(r / B.shape[0], 5)))
    write_rows("e5_overlap", OVERLAP_ROWS)
