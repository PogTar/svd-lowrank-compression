"""Turn results/*.csv into the paper's results figures (vector PDF) and LaTeX table.

Outputs in figures_results/: fig_res_spectra.pdf, fig_res_acc_vs_rho.pdf, fig_res_lora.pdf,
table_main.tex, summary.txt. The style matches the explanatory figures of the paper.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGS, RESULTS, log

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, PALE = "#191919", "#666666", "#d9d9d9", "#9c9c9c"
TEXTW = 6.3
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
NAMES = {"mlp": "MLP, Fashion-MNIST", "cnn": "CNN, CIFAR-10"}


def _csv(name):
    p = RESULTS / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png", dpi=110)
    plt.close(fig)
    log(f"figure: {name}.pdf")


def fig_spectra():
    df, sm = _csv("e2_spectra"), _csv("e2_spectra_summary")
    if df is None:
        return
    seed = df.seed.min()
    models = [m for m in ("mlp", "cnn") if m in set(df.model)]
    fig, axes = plt.subplots(len(models), 2, figsize=(TEXTW, 2.3 * len(models)), squeeze=False,
                             gridspec_kw=dict(wspace=0.3, hspace=0.6))
    for row, model in zip(axes, models):
        d = df[(df.model == model) & (df.seed == seed)]
        s = sm[(sm.model == model) & (sm.seed == seed)]
        sizes = s[s.kind == "trained"].assign(sz=lambda t: t.m * t.n)
        layer = sizes.sort_values("sz").iloc[-1].layer           # largest layer
        ax = row[0]
        for kind, c, lab in (("init", PALE, r"$W_0$"), ("trained", BLUE, r"$W$"), ("update", ORANGE, r"$\Delta W$"),
                             ("random", GRID, "random")):
            e = d[(d.layer == layer) & (d.kind == kind)]
            ax.semilogy(e.i, e.sigma_rel, color=c, label=lab, lw=1.6 if kind != "random" else 1.2)
        ax.set_title(f"{NAMES[model]}: layer {layer}", color=INK)
        ax.set_xlabel(r"index $i$"); ax.set_ylabel(r"$\sigma_i/\sigma_1$")
        ax.set_ylim(bottom=max(1e-4, ax.get_ylim()[0]))
        ax.legend(fontsize=7.5, ncol=2)
        ax = row[1]
        layers = list(dict.fromkeys(s.layer))
        x = np.arange(len(layers))
        for j, (kind, c, lab) in enumerate((("trained", BLUE, r"$W$"), ("update", ORANGE, r"$\Delta W$"),
                                            ("inputs", AQUA, "inputs $X$"))):
            v = [s[(s.layer == l) & (s.kind == kind)].k90.iloc[0] / s[(s.layer == l) & (s.kind == kind)].full_rank.iloc[0]
                 for l in layers]
            ax.bar(x + (j - 1) * 0.27, v, width=0.25, color=c, label=lab)
        ks = [s[(s.layer == l) & (s.kind == "trained")].k_star.iloc[0] / s[(s.layer == l) & (s.kind == "trained")].full_rank.iloc[0]
              for l in layers]
        ax.plot(x, ks, "_", color=INK, ms=12, mew=1.5, label=r"break-even $k^*$")
        ax.set_xticks(x, [f"L{j + 1}" for j in range(len(layers))], fontsize=7.5)
        ax.set_ylabel(r"$k_{90}$ / full rank"); ax.set_ylim(0, 1.35); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_title("rank for 90% energy, per layer", color=INK)
        ax.legend(fontsize=7, ncol=4, loc="upper center", handlelength=1.2, columnspacing=0.8)
    save(fig, "fig_res_spectra")


def fig_acc():
    df, base = _csv("e3_compression"), _csv("e1_baselines")
    if df is None:
        return
    models = [m for m in ("mlp", "cnn") if m in set(df.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(TEXTW, 2.5), squeeze=False, gridspec_kw=dict(wspace=0.28))
    for ax, model in zip(axes[0], models):
        d = df[df.model == model]
        for method, c in (("plain", BLUE), ("data_aware", ORANGE)):
            for ft, ls in ((0, "--"), (1, "-")):
                g = d[(d.method == method) & (d.finetuned == ft)].groupby("rho").test_acc
                mu, sd = g.mean(), g.std().fillna(0)
                lab = f"{'plain' if method == 'plain' else 'data-aware'}{' + FT' if ft else ''}"
                ax.plot(mu.index, mu.values, ls, color=c, label=lab, marker="o", ms=3.5)
                ax.fill_between(mu.index, mu - sd, mu + sd, color=c, alpha=0.12, lw=0)
        b = base[base.model == model].test_acc.mean()
        ax.axhline(b, color=INK2, lw=0.9, ls=":")
        ax.text(d.rho.min(), b, " uncompressed", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xlabel(r"parameter fraction $\rho$ of compressed layers"); ax.set_ylabel("test accuracy (%)")
        ax.set_title(NAMES[model], color=INK)
    axes[0, -1].legend(fontsize=7.5, loc="lower right")
    save(fig, "fig_res_acc_vs_rho")


def fig_lora():
    en, acc = _csv("e5_deltaW_energy"), _csv("e5_lora_accuracy")
    if en is None or acc is None:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTW, 2.4), gridspec_kw=dict(wspace=0.3))
    for col, c, lab in (("energy_plain", BLUE, r"$E_r(\Delta W)$"), ("energy_data_aware", ORANGE, r"$E_r(\Delta W K)$, data-aware")):
        g = en.groupby("r")[col]
        a1.plot(g.mean().index, g.mean().values, "-o", color=c, ms=3.5, label=lab)
        a1.fill_between(g.mean().index, g.min(), g.max(), color=c, alpha=0.12, lw=0)
    a1.set_xscale("log", base=2); a1.set_ylim(0, 1.02)
    a1.set_xlabel("rank $r$"); a1.set_ylabel("retained energy")
    a1.set_title("energy of the full fine-tuning update", color=INK)
    a1.legend(fontsize=7.5, loc="lower right")
    lo = acc[acc.method == "lora"].groupby("r").val_acc
    a2.errorbar(lo.mean().index, lo.mean().values, yerr=lo.std().fillna(0).values, color=BLUE, marker="o", ms=4,
                capsize=2, label="LoRA")
    full = acc[acc.method == "full"].val_acc.mean()
    a2.axhline(full, color=INK2, ls=":", lw=0.9)
    a2.text(lo.mean().index.min(), full, " full fine-tuning", va="bottom", fontsize=7.5, color=INK2)
    a2.set_xscale("log", base=2); a2.set_xlabel("rank $r$"); a2.set_ylabel("validation accuracy (%)")
    a2.set_title("LoRA accuracy vs rank", color=INK)
    save(fig, "fig_res_lora")


def table_main():
    df, base = _csv("e3_compression"), _csv("e1_baselines")
    if df is None:
        return
    want = [r for r in (0.3, 0.5, 0.7) if r in set(df.rho.round(3))] or sorted(set(df.rho))[:3]
    lines = [r"\begin{tabular}{@{}ll" + "c" * len(want) + "c@{}}", r"\toprule",
             "Model & Method & " + " & ".join(f"$\\rho={r}$" for r in want) + r" & Uncompressed \\", r"\midrule"]
    for model in ("mlp", "cnn"):
        d = df[df.model == model]
        if d.empty:
            continue
        b = base[base.model == model].test_acc
        first = True
        for method, ft, name in (("plain", 0, "Plain SVD"), ("data_aware", 0, "Data-aware SVD"),
                                 ("plain", 1, "Plain SVD + FT"), ("data_aware", 1, "Data-aware SVD + FT")):
            cells = []
            for r in want:
                v = d[(d.method == method) & (d.finetuned == ft) & (d.rho.round(3) == r)].test_acc
                cells.append(f"{v.mean():.1f} $\\pm$ {v.std():.1f}" if len(v) > 1 else f"{v.mean():.1f}")
            unc = (f"\\multirow{{4}}{{*}}{{{b.mean():.1f}}}" if first else "")
            lines.append(f"{model.upper() if first else ''} & {name} & " + " & ".join(cells) + f" & {unc} \\\\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (FIGS / "table_main.tex").write_text("\n".join(lines))
    log("table: table_main.tex")


def summary():
    out = []
    b = _csv("e1_baselines")
    if b is not None:
        for m, g in b.groupby("model"):
            out.append(f"{m}: baseline {g.test_acc.mean():.2f} +- {g.test_acc.std():.2f}% over {len(g)} seeds, "
                       f"{int(g.params.iloc[0])} params")
    s = _csv("e2_spectra_summary")
    if s is not None:
        for (m, k), g in s[s.kind.isin(["trained", "update", "inputs"])].groupby(["model", "kind"]):
            out.append(f"{m} {k}: mean k90/full-rank = {(g.k90 / g.full_rank).mean():.2f}")
    c = _csv("e3_compression")
    if c is not None:
        for (m, r), g in c.groupby(["model", "rho"]):
            p = g[(g.method == "plain") & (g.finetuned == 0)].test_acc.mean()
            d = g[(g.method == "data_aware") & (g.finetuned == 0)].test_acc.mean()
            out.append(f"{m} rho={r}: plain {p:.2f}% vs data-aware {d:.2f}% (no FT)")
    a = _csv("e5_lora_accuracy")
    if a is not None:
        for (meth, r), g in a.groupby(["method", "r"]):
            out.append(f"{meth} r={r}: {g.val_acc.mean():.2f}% ({int(g.trainable_params.iloc[0])} trainable)")
    (FIGS / "summary.txt").write_text("\n".join(out))
    print("\n".join(out))


def main(cfg=None, args=None):
    fig_spectra(); fig_acc(); fig_lora(); table_main(); summary()


if __name__ == "__main__":
    main()
