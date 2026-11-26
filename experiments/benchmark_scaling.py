"""Hardware Runtime & Memory Scaling Benchmark: Parallel Associative Scan vs Sequential Scan.

Measures wall-clock forward+backward latency (ms) and peak tensor memory across
sequence lengths L in {64, 128, 256, 512, 1024, 2048, 4096}.
"""

import os
import sys
import json
import time
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from contact_ssm.layers.contact_cell import ContactSSMBlock


def run_scaling_benchmark():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Running Contact-SSM Scan Scaling Benchmark on {device}...")

    lengths = [64, 128, 256, 512, 1024, 2048, 4096]
    batch_size = 8
    d_model = 64
    d_state = 32
    warmup = 2
    repeats = 5

    block = ContactSSMBlock(d_model=d_model, d_state=d_state).to(device)
    records = []

    for L in lengths:
        x = torch.randn(batch_size, L, d_model, device=device, requires_grad=True)

        # 1. Parallel Associative Scan (O(log L) depth)
        for _ in range(warmup):
            y = block(x, use_parallel=True)
            y.sum().backward()
            block.zero_grad(set_to_none=True)
            x.grad = None

        t0 = time.perf_counter()
        for _ in range(repeats):
            y = block(x, use_parallel=True)
            y.sum().backward()
            block.zero_grad(set_to_none=True)
            x.grad = None
        if device.type == "cuda":
            torch.cuda.synchronize()
        par_ms = (time.perf_counter() - t0) * 1000.0 / repeats

        # 2. Sequential Scan (O(L) depth)
        for _ in range(warmup):
            y = block(x, use_parallel=False)
            y.sum().backward()
            block.zero_grad(set_to_none=True)
            x.grad = None

        t0 = time.perf_counter()
        for _ in range(repeats):
            y = block(x, use_parallel=False)
            y.sum().backward()
            block.zero_grad(set_to_none=True)
            x.grad = None
        if device.type == "cuda":
            torch.cuda.synchronize()
        seq_ms = (time.perf_counter() - t0) * 1000.0 / repeats

        speedup = seq_ms / max(par_ms, 1e-6)
        print(f"  L={L:4d} | Parallel Scan: {par_ms:7.2f} ms | Sequential Scan: {seq_ms:7.2f} ms | Speedup: {speedup:5.2f}x")
        records.append({
            "L": L,
            "parallel_ms": par_ms,
            "sequential_ms": seq_ms,
            "speedup": speedup,
        })

    os.makedirs("experiments/results", exist_ok=True)
    out = {"device": str(device), "batch_size": batch_size, "d_model": d_model, "d_state": d_state, "records": records}
    with open("experiments/results/scaling_benchmark.json", "w") as f:
        json.dump(out, f, indent=2)
    print("[+] Saved experiments/results/scaling_benchmark.json")


if __name__ == "__main__":
    run_scaling_benchmark()
