"""Measure step time and memory for the proxy and final shapes.

Run inside a Slurm GPU allocation (see scripts/timing.sbatch), or locally:
    python scripts/timing.py --batch-size 8

Uses random tokens: the embedding lookup and all matrix shapes are identical to
real data, so the timing is representative without touching the dataset.
"""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pysrc"))
from helpers.infrastructure import DEFAULTS, build_optimizer
from model import Config, GPT
from train import make_targets, train_step

DEVICE = torch.device("cuda")


def bench(name, layers, heads, width, kv_heads=0, ffn_hidden=0, batch_size=32, steps=5):
    torch.manual_seed(0)
    config = Config(vocab_size=4096, context=512, layers=layers, heads=heads,
                    width=width, kv_heads=kv_heads, ffn_hidden=ffn_hidden)
    model = GPT(config).to(DEVICE)
    training = dict(DEFAULTS, layers=layers, heads=heads, width=width,
                    kv_heads=kv_heads, ffn_hidden=ffn_hidden, context=512)
    optimizer = build_optimizer(model, training)
    x, y = make_targets(torch.randint(4096, (batch_size, 513), device=DEVICE))

    for _ in range(2):
        train_step(model, optimizer, x, y, nullcontext())
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(steps):
        loss, grad_norm = train_step(model, optimizer, x, y, nullcontext())
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / steps
    free, total = torch.cuda.mem_get_info()
    print(f"{name}: {seconds:.3f} s/step  {batch_size * 512 / seconds / 1000:.1f}k tok/s  "
          f"peak_alloc {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB  "
          f"free_after {free / 2**30:.2f}/{total / 2**30:.2f} GiB  "
          f"loss {loss:.2f}  grad_norm {grad_norm:.2f}", flush=True)
    del model, optimizer
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--only", choices=("all", "proxy", "final"), default="all")
    args = parser.parse_args()

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    props = torch.cuda.get_device_properties(0)
    print(f"memory: {props.total_memory / 2**30:.2f} GiB", flush=True)
    print(f"torch: {torch.__version__}  cuda: {torch.version.cuda}", flush=True)

    if args.only in ("all", "proxy"):
        bench("proxy MHA 15.7M", 8, 6, 384,
              batch_size=args.batch_size, steps=args.steps)
        bench("proxy GQA K3 15.7M", 8, 6, 384, kv_heads=3, ffn_hidden=1152,
              batch_size=args.batch_size, steps=args.steps)
    if args.only in ("all", "final"):
        bench("final MHA 27.8M", 8, 8, 512,
              batch_size=args.batch_size, steps=args.steps)
        bench("final GQA K4 28.1M", 8, 8, 512, kv_heads=4, ffn_hidden=1600,
              batch_size=args.batch_size, steps=args.steps)


if __name__ == "__main__":
    main()
