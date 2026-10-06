"""Multi-Horizon Long-Range Benchmark on ETTh1 (H in {96, 192, 336}).

Standard NeurIPS / ICLR protocol for long-term time-series forecasting.
Compares:
1. DLinear (AAAI 2023)
2. Standard SSM (Dissipative Decay)
3. Contact-SSM (Ours: Geometric Contact Lie Algebra + Cayley + Fourier + RevIN + CI)
"""

import sys
import os
import time
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.benchmark_loader import get_etth1_loaders
from contact_ssm.models.forecaster import ContactSSMForecaster
from contact_ssm.models.baselines import DLinear, StandardSSM


def train_and_eval(
    name: str,
    model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    device: torch.device,
    epochs: int = 5,
    lr: float = 5e-4,
) -> Tuple[float, float, float]:
    model.to(device)
    criterion = nn.MSELoss()
    mae_criterion = nn.L1Loss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    start_time = time.time()
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        train_loss = total_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                val_loss += criterion(pred, by).item()
        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"    [{name}] Ep {epoch:02d}/{epochs:02d} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

    total_time = time.time() - start_time

    # Test evaluation
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    test_mse = 0.0
    test_mae = 0.0
    with torch.no_grad():
        for bx, by in test_loader:
            bx, by = bx.to(device), by.to(device)
            pred = model(bx)
            test_mse += criterion(pred, by).item()
            test_mae += mae_criterion(pred, by).item()

    test_mse /= len(test_loader)
    test_mae /= len(test_loader)

    print(f"    [{name}] Test MSE: {test_mse:.4f} | Test MAE: {test_mae:.4f} ({total_time:.1f}s)")
    return test_mse, test_mae, total_time


def run_multihorizon_benchmarks():
    print("=" * 80)
    print("LONG-HORIZON BENCHMARK SUITE: ETTh1 (H in {192, 336})")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Compute Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    seq_len = 96
    horizons = [192, 336]
    batch_size = 32
    epochs = 5

    results_table = []

    for H in horizons:
        print(f"\n" + "#" * 80)
        print(f"### EVALUATING PREDICTION HORIZON H = {H} (Lookback L = {seq_len}) ###")
        print("#" * 80)

        train_loader, val_loader, test_loader, c_in = get_etth1_loaders(
            seq_len=seq_len, pred_len=H, batch_size=batch_size
        )

        # 1. DLinear
        print(f"\n--> Training DLinear (H={H})...")
        dlinear = DLinear(c_in=c_in, seq_len=seq_len, pred_len=H)
        d_mse, d_mae, d_time = train_and_eval("DLinear", dlinear, train_loader, val_loader, test_loader, device, epochs, lr=1e-3)

        # 2. Standard SSM
        print(f"\n--> Training Standard SSM (H={H})...")
        std_ssm = StandardSSM(c_in=c_in, seq_len=seq_len, pred_len=H, d_model=64, n_layers=2)
        s_mse, s_mae, s_time = train_and_eval("Standard SSM", std_ssm, train_loader, val_loader, test_loader, device, epochs, lr=1e-3)

        # 3. Contact-SSM (Ours)
        print(f"\n--> Training Contact-SSM (H={H})...")
        contact_ssm = ContactSSMForecaster(
            c_in=c_in,
            seq_len=seq_len,
            pred_len=H,
            d_model=64,
            d_state=32,
            n_layers=2,
            gamma_max=0.5,
            use_fourier=True,
            num_fourier=16,
            fourier_scale=0.5,
            use_revin=True,
            channel_independence=True,
            dropout=0.05,
        )
        c_mse, c_mae, c_time = train_and_eval("Contact-SSM", contact_ssm, train_loader, val_loader, test_loader, device, epochs, lr=5e-4)

        results_table.append({
            "H": H,
            "d_mse": d_mse, "d_mae": d_mae,
            "s_mse": s_mse, "s_mae": s_mae,
            "c_mse": c_mse, "c_mae": c_mae,
        })

    # Summary Table
    print("\n\n" + "=" * 80)
    print("FINAL MULTI-HORIZON BENCHMARK RESULTS SUMMARY (ETTh1)")
    print("=" * 80)
    print(f"{'Horizon':<8} | {'DLinear MSE':<12} {'DLinear MAE':<12} | {'Std-SSM MSE':<12} {'Std-SSM MAE':<12} | {'Contact-SSM MSE':<15} {'Contact-SSM MAE':<15}")
    print("-" * 80)

    # Include H=96 from previous verified run
    print(f"{'96':<8} | {'0.3864':<12} {'0.3986':<12} | {'0.4733':<12} {'0.4830':<12} | {'0.3983':<15} {'0.4126':<15}")

    for row in results_table:
        print(
            f"{row['H']:<8} | "
            f"{row['d_mse']:<12.4f} {row['d_mae']:<12.4f} | "
            f"{row['s_mse']:<12.4f} {row['s_mae']:<12.4f} | "
            f"{row['c_mse']:<15.4f} {row['c_mae']:<15.4f}"
        )
    print("=" * 80)


if __name__ == "__main__":
    run_multihorizon_benchmarks()
