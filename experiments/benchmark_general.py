"""General Real-World Benchmark Runner (ETTh2, ETTm1, ETTm2).

Evaluates:
1. DLinear (AAAI 2023)
2. Standard SSM (Mamba-style dissipative decay)
3. Contact-SSM (Ours: Geometric Contact Lie Algebra + Cayley + RevIN + CI)
"""

import sys
import os
import time
import argparse
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Dict, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.benchmark_loader import StandardBenchmarkDataset
from torch.utils.data import DataLoader
from contact_ssm.models.forecaster import ContactSSMForecaster
from contact_ssm.models.baselines import DLinear, StandardSSM


def get_dataset_loaders(
    csv_path: str,
    seq_len: int = 96,
    pred_len: int = 96,
    batch_size: int = 32,
):
    train_ds = StandardBenchmarkDataset(csv_path, split="train", seq_len=seq_len, pred_len=pred_len)
    scaler = (train_ds.mean, train_ds.std)
    val_ds = StandardBenchmarkDataset(csv_path, split="val", seq_len=seq_len, pred_len=pred_len, scaler=scaler)
    test_ds = StandardBenchmarkDataset(csv_path, split="test", seq_len=seq_len, pred_len=pred_len, scaler=scaler)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    num_channels = train_ds.data.shape[1]
    return train_loader, val_loader, test_loader, num_channels


def train_and_eval(
    name: str,
    model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    device: torch.device,
    epochs: int = 5,
    lr: float = 5e-4,
) -> Dict[str, float]:
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[{name}] Parameters: {total_params:,} | Training started (Epochs={epochs}, LR={lr})...")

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

        print(f"  [{name}] Epoch {epoch:02d}/{epochs:02d} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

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

    print(f"[{name}] >>> Test MSE: {test_mse:.4f} | Test MAE: {test_mae:.4f} ({total_time:.1f}s)")
    return {
        "params": total_params,
        "test_mse": test_mse,
        "test_mae": test_mae,
        "time": total_time,
    }


def run_benchmark(dataset_name: str = "ETTh2"):
    csv_path = f"data/datasets/{dataset_name}.csv"
    print("=" * 75)
    print(f"REAL-WORLD BENCHMARK EVALUATION ON: {dataset_name}")
    print("=" * 75)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    seq_len = 96
    pred_len = 96
    batch_size = 32
    epochs = 5

    train_loader, val_loader, test_loader, c_in = get_dataset_loaders(
        csv_path, seq_len=seq_len, pred_len=pred_len, batch_size=batch_size
    )

    results = {}

    # 1. DLinear
    dlinear = DLinear(c_in=c_in, seq_len=seq_len, pred_len=pred_len)
    results["DLinear (AAAI 23)"] = train_and_eval("DLinear", dlinear, train_loader, val_loader, test_loader, device, epochs, lr=1e-3)

    # 2. Standard SSM
    std_ssm = StandardSSM(c_in=c_in, seq_len=seq_len, pred_len=pred_len, d_model=64, n_layers=2)
    results["Standard SSM"] = train_and_eval("Standard SSM", std_ssm, train_loader, val_loader, test_loader, device, epochs, lr=1e-3)

    # 3. Contact-SSM (Ours: Pure Linear)
    contact_linear = ContactSSMForecaster(
        c_in=c_in,
        seq_len=seq_len,
        pred_len=pred_len,
        d_model=64,
        d_state=32,
        n_layers=2,
        embedding_type="linear",
        use_revin=True,
        channel_independence=True,
        dropout=0.05,
    )
    results["Contact-SSM (Linear)"] = train_and_eval("Contact-SSM (Linear)", contact_linear, train_loader, val_loader, test_loader, device, epochs, lr=5e-4)

    # 4. Contact-SSM (Ours: Mexican Hat Wavelet)
    contact_wavelet = ContactSSMForecaster(
        c_in=c_in,
        seq_len=seq_len,
        pred_len=pred_len,
        d_model=64,
        d_state=32,
        n_layers=2,
        embedding_type="wavelet",
        num_basis=16,
        basis_scale=1.0,
        use_revin=True,
        channel_independence=True,
        dropout=0.05,
    )
    results["Contact-SSM (Wavelet)"] = train_and_eval("Contact-SSM (Wavelet)", contact_wavelet, train_loader, val_loader, test_loader, device, epochs, lr=5e-4)

    # Summary Table
    print("\n" + "=" * 75)
    print(f"BENCHMARK RESULTS SUMMARY ON {dataset_name} (L=96, H=96)")
    print("=" * 75)
    print(f"{'Model Architecture':<28} | {'Test MSE':<12} | {'Test MAE':<12} | {'Params':<10}")
    print("-" * 75)
    for name, res in results.items():
        print(
            f"{name:<28} | "
            f"{res['test_mse']:<12.4f} | "
            f"{res['test_mae']:<12.4f} | "
            f"{res['params']:<10,d}"
        )
    print("=" * 75)


if __name__ == "__main__":
    run_benchmark("ETTh2")
