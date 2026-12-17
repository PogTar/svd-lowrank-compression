# Low-Rank Compression of Neural Networks via the SVD — experiments

Code and results for the paper *Low-Rank Compression of Neural Networks via the SVD*: plain and
data-aware (activation-weighted) truncated SVD for compressing MLPs and CNNs, and an analysis of
why low-rank fine-tuning (LoRA) works, through the spectrum of the full fine-tuning update ΔW.
One command runs everything; results land in CSV files, and the results figures and LaTeX table
are produced automatically.

The results in `results/` and `figures_results/` were produced with the `FULL` settings of
`config.py` (3 seeds) on an NVIDIA RTX 3060 under WSL2, PyTorch 2.14 + CUDA 13.

## Main results

**Baselines (E1).** MLP on Fashion-MNIST 89.62 ± 0.29 %, CNN on CIFAR-10 91.82 ± 0.18 % (3 seeds).

**Compression without fine-tuning (E3)**, accuracy at keep-ratio ρ (fraction of each layer's parameters kept):

| ρ | CNN plain SVD | CNN data-aware SVD | MLP plain SVD | MLP data-aware SVD |
|---|---|---|---|---|
| 0.5 | 75.05 % | 76.39 % | 89.38 % | 89.37 % |
| 0.6 | 84.41 % | 88.24 % | 89.51 % | 89.46 % |
| 0.7 | 87.92 % | 91.07 % | 89.56 % | 89.47 % |
| 0.8 | 89.13 % | 91.57 % | 89.55 % | 89.52 % |

Data-aware SVD keeps the CNN within 0.8 points of the baseline at ρ = 0.7, where plain SVD loses 3.9.
The MLP is robust to either method (85–86 % even at ρ = 0.1). Full tables with fine-tuning: `figures_results/summary.txt`, `results/e3_compression.csv`.

**LoRA vs full fine-tuning (E5)**, DistilBERT on SST-2, validation accuracy, mean ± std over 3 seeds:

| Method | Accuracy | LoRA adapter parameters |
|---|---|---|
| Full fine-tuning | 90.29 ± 0.29 % | (66,955,010 trained) |
| LoRA r = 1 | 89.14 ± 0.07 % | 18,432 |
| LoRA r = 2 | 89.30 ± 0.40 % | 36,864 |
| LoRA r = 4 | 89.22 ± 0.64 % | 73,728 |
| LoRA r = 8 | 90.18 ± 0.95 % | 147,456 |
| LoRA r = 16 | 90.33 ± 0.69 % | 294,912 |

The classification head (592,130 parameters) is trained in every LoRA run as well. The full update ΔW is
*not* low-rank in the plain sense (rank 16 holds 53 % of its energy), but weighted by the actual inputs
it is: rank 16 holds 90 %, rank 1 already 62 %. LoRA's subspace overlaps the top directions of ΔW
10–240× more than a random subspace (φ(r) ≈ 0.22–0.31 vs r/m ≈ 0.001–0.02).

**Latency (E6)**, speed-up of the compressed model at ρ = 0.25: up to 1.5× on CPU and for the CNN on GPU at
batch 128; *slower* on GPU for small workloads (MLP, batch 1), where the extra kernel launch of the
factorised layer outweighs the saved FLOPs. Raw timings: `results/e6_latency.csv`.

## Repository layout

| Path | Contents |
|---|---|
| `run_all.py`, `config.py` | entry point and all settings |
| `common.py`, `lowrank.py` | shared training/data code; SVD, data-aware SVD and factorised layers |
| `e0_*.py` … `e6_*.py`, `make_figures.py` | the experiments (table below) |
| `results/` | every CSV produced by the full run, plus the E5/E6 logs |
| `figures_results/` | figures (PDF/PNG), `table_main.tex`, `summary.txt` |

Not in the repository (re-created by the scripts): `data/` (datasets, local model files), `checkpoints/`
(trained weights), quick-mode outputs.

| Experiment | What it does | Fills in the paper |
|---|---|---|
| E0 `e0_sanity.py` | Checks Eckart–Young, Theorem 4.1, Corollary 4.2 and the layer code numerically | (must pass) |
| E1 `e1_baselines.py` | Trains the MLP on Fashion-MNIST and the CNN on CIFAR-10 (3 seeds) | Sec. 6, baselines |
| E2 `e2_spectra.py` | Singular values of W, W₀, ΔW, a random matrix and the inputs, per layer | Fig. results-1 |
| E3 `e3_compression.py` | Accuracy vs compression for plain and data-aware SVD, with/without fine-tuning; damping λ sweep | Fig. results-2, Table 1 |
| E4 `e4_allocation.py` | Energy-based vs uniform ranks at equal budget; layer sensitivity; pruning baseline | Sec. 7.3 |
| E5 `e5_lora.py` | DistilBERT on SST-2: full fine-tuning vs LoRA (r = 1…16); spectra of ΔW (plain and data-aware); overlap φ(r) | Fig. results-3, Sec. 5 |
| E6 `e6_latency.py` | Inference time, original vs compressed (CPU and GPU) | Discussion |
| `make_figures.py` | Results figures (PDF) + `table_main.tex` + `summary.txt` | Sec. 7 |

---

## 1. Check the GPU driver

Open **PowerShell** and run:

```powershell
nvidia-smi
```

You should see the RTX 3090 and a driver version. If the command is not found, install the
latest driver from nvidia.com (GeForce drivers) and restart.

## 2. Install Python and create an environment

Install **Python 3.12** from python.org (tick *Add python.exe to PATH* during setup).
Then, in PowerShell, go to this folder and create a virtual environment:

```powershell
cd C:\path\to\svd_experiments
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run `Activate.ps1`, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Your prompt now starts with `(.venv)`. Activate it again in every new PowerShell window.

(Conda works too: `conda create -n svd python=3.12`, then `conda activate svd`.)

## 3. Install PyTorch with CUDA — first, and from pytorch.org

Go to **pytorch.org → Get Started**, choose *Stable / Windows / Pip / Python / CUDA (newest
offered)*, and run the command it shows. It looks like:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

(The `cu126` part changes over time — copy the exact command from the website.)
Do **not** install plain `pip install torch` first: on Windows that gives a CPU-only build.

## 4. Install the other packages

```powershell
pip install -r requirements.txt
```

## 5. Verify the GPU is visible to PyTorch

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected: `... True NVIDIA GeForce RTX 3090`. If it prints `False`, PyTorch is a CPU build —
repeat step 3 (first `pip uninstall torch torchvision`).

## 6. Smoke test (1–3 minutes)

```powershell
python run_all.py --quick
```

This runs every experiment on tiny data (scikit-learn digits and a tiny random DistilBERT, no
downloads) and writes to `results_quick/`, so it never mixes with real results. The last line
must say `done.` and E0 must report `all 9 checks passed`.

## 7. Full run

```powershell
python run_all.py
```

First run downloads Fashion-MNIST and CIFAR-10 (~200 MB into `data/`) and DistilBERT + SST-2
from Hugging Face (~300 MB). Rough time on an RTX 3090: **3–5 hours in total**
(E1 ≈ 20–30 min, E3 ≈ 45–60 min, E4 ≈ 45–60 min, E5 ≈ 1.5–2.5 h, the rest minutes).
These are estimates; the log prints the time of every step.

Useful options:

```powershell
python run_all.py --only e1 e2 e3      # just some experiments
python run_all.py --skip e5            # everything except LoRA
python run_all.py --only fig           # redraw figures/table from existing CSVs
python run_all.py --only e3 --fresh    # redo E3 from scratch
```

**Hugging Face rate limit (HTTP 429)?** E5 can run without the Hub:

* SST-2 is read from `data/SST-2/train.tsv` and `dev.tsv`; if they are missing, the original GLUE zip
  (`https://dl.fbaipublicfiles.com/glue/data/SST-2.zip`) is downloaded and unpacked there. The Hub is the last resort.
* The model is read from `data/models/distilbert-base-uncased/` if that folder holds `config.json`,
  `tokenizer.json`, `tokenizer_config.json`, `vocab.txt` and `model.safetensors` (download them in a browser
  from the model page on huggingface.co); then from the Hugging Face cache; then from the Hub.
* With both in place, run with `HF_HUB_OFFLINE=1` so nothing contacts the Hub.

**Interrupted?** Just run the same command again: finished rows are kept and skipped.
To keep the PC from sleeping during the run: *Settings → System → Power → Screen and sleep →
Never* (while plugged in).

## 8. Sending the results back

Everything needed for the paper is in two folders:

* `results\` — all CSV files;
* `figures_results\` — figures (PDF/PNG), `table_main.tex`, `summary.txt`.

Either zip these two folders and attach the zip in the chat, or open the chat in the Claude
desktop app on this PC and connect this folder with **Add folder**, so Claude can read them
directly. The `checkpoints\` folder (trained weights) is not needed.

---

## Settings

All hyperparameters are in `config.py` (`FULL` for the paper, `QUICK` for the smoke test):
seeds, epochs, learning rates, the compression ratios ρ, energy thresholds, the damping
λ (`lam_rel`), and the LoRA ranks. Change them there, not in the experiment files.

## Implementation notes (for the paper's Section 6)

* Compressed layers: all Linear and Conv2d layers except the final classifier. A conv kernel is
  reshaped to `C_out × (C_in·h·w)` (the patch order of `F.unfold`), factorised, and replaced by an
  h×w conv with k channels followed by a 1×1 conv.
* Rank for a ratio ρ: `k = floor(ρ · mn/(m+n))`, so every layer keeps the fraction ρ of its parameters.
* Data-aware SVD (Algorithm 1): `X Xᵀ` is accumulated from 1,024 training images with forward
  hooks on the *original* model (64 random patch positions per image for convs), damped with
  `λ = lam_rel · tr(XXᵀ)/n`, factored by Cholesky, and `R` is obtained by a triangular solve.
  A separate set of 1,024 images measures each layer's relative output error.
* Factor balance: both methods split the rank-k product as `L = U√S`, `R = √S Vᵀ`. For data-aware
  SVD the product `W* = L R` is re-split with its own SVD; without this the factors have very
  different scales and fine-tuning diverges. The product itself is unchanged.
* SVDs are computed in float64 on the CPU; training uses bf16 mixed precision on the GPU.
* LoRA: rank r on `q_lin` and `v_lin` of every layer, α = 2r, no dropout; the classification head
  is trained in both LoRA and full fine-tuning. `X Xᵀ` for the data-aware energy of ΔW is collected
  from the pretrained model on 512 training sentences, padding tokens excluded.
