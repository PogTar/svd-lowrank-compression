"""E6 (optional): inference time of original vs compressed models on CPU and GPU."""
import time

import torch

from common import get_device, input_spec, load_trained, log, write_rows
from lowrank import compress_model, uniform_ranks


@torch.no_grad()
def time_model(model, x, warmup, repeats):
    model.eval()
    for _ in range(warmup):
        model(x)
    if x.is_cuda:
        torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model(x)
        if x.is_cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    return 1000 * times[len(times) // 2]  # median, ms


def main(cfg, args):
    lc = cfg["latency"]
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    rows = []
    seed = cfg["seeds"][0]
    for kind in ("mlp", "cnn"):
        ds = cfg[kind]["dataset"]
        ch, size = input_spec(ds)
        for dev in devices:
            base = load_trained(kind, ds, seed, dev)
            models = {"original": base}
            for rho in lc["rhos"]:
                models[f"rho={rho}"] = compress_model(base, uniform_ranks(base, rho), "plain")
            for bs in lc["batch_sizes"]:
                x = torch.randn(bs, ch, size, size, device=dev)
                for label, m in models.items():
                    ms = time_model(m, x, lc["warmup"], lc["repeats"])
                    rows.append(dict(model=kind, device=dev.type, batch_size=bs, variant=label, median_ms=round(ms, 4)))
                    log(f"E6 {kind} {dev.type} bs={bs} {label:>9}: {ms:.3f} ms")
    write_rows("e6_latency", rows)
