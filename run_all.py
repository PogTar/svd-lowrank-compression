"""Run the experiments of the paper.

    python run_all.py --quick            # 2-5 minute smoke test (small data, CPU is fine)
    python run_all.py                    # full run (needs a GPU; see README)
    python run_all.py --only e3 e4       # selected experiments
    python run_all.py --fresh            # ignore earlier results and start over

Results go to results/*.csv; figures and the LaTeX table to figures_results/.
Experiments resume where they stopped if interrupted (unless --fresh).
"""
import argparse
import importlib
import os
import sys
import time

if "--quick" in sys.argv:
    os.environ["SVD_QUICK"] = "1"   # must be set before common.py is imported

import torch

import config
from common import RESULTS, log

ORDER = ["e0", "e1", "e2", "e3", "e4", "e5", "e6", "fig"]
MODULES = {"e0": "e0_sanity", "e1": "e1_baselines", "e2": "e2_spectra", "e3": "e3_compression",
           "e4": "e4_allocation", "e5": "e5_lora", "e6": "e6_latency", "fig": "make_figures"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="small smoke test")
    p.add_argument("--only", nargs="+", choices=ORDER, help="run only these experiments")
    p.add_argument("--skip", nargs="+", choices=ORDER, default=[], help="skip these experiments")
    p.add_argument("--fresh", action="store_true", help="delete earlier results of the experiments run")
    args = p.parse_args()
    cfg = config.QUICK if args.quick else config.FULL
    todo = [e for e in (args.only or ORDER) if e not in args.skip]

    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    log(f"mode: {'QUICK' if args.quick else 'FULL'} | device: {dev} | torch {torch.__version__} | experiments: {todo}")
    if not args.quick and not torch.cuda.is_available():
        log("WARNING: no GPU found. The full run would take many hours on CPU. Check the CUDA install (README).")
    torch.backends.cudnn.benchmark = True
    for e in todo:
        t0 = time.time()
        log(f"===== {e}: {MODULES[e]} =====")
        importlib.import_module(MODULES[e]).main(cfg, args)
        log(f"===== {e} finished in {(time.time() - t0) / 60:.1f} min =====")
    log(f"done. Results are in {RESULTS}")


if __name__ == "__main__":  # required on Windows because DataLoader workers re-import this file
    main()
