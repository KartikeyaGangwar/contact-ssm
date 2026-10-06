"""Head-to-Head Benchmark on Standard Real-World Time Series: ETTh1.

Target: NeurIPS / ICLR Benchmarking Protocol.
Evaluates:
1. DLinear (Zeng et al., AAAI 2023) - Linear SOTA
2. Standard SSM - Purely dissipative diagonal state-space model
3. Contact-SSM (Ours) - Geometric Contact SSM with Lie Algebra & Cayley Invariance
"""

import sys
import os
import time
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Dict, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.benchmark_loader import get_etth1_loaders
from contact_ssm.models.forecaster import ContactSSMForecaster
from contact_ssm.models.baselines import DLinear, StandardSSM


def train_and_eval_model(
    name: str,
    model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    device: torch.device,
    epochs: int = 5,
    lr: float = 1e-3,
) -> Dict[str, float]:
    print(f"\n[{name}] Training started (Epochs={epochs}, LR={lr})...")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{name}] Trainable parameters: {total_params:,}")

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

        print(f"  Epoch {epoch:02d}/{epochs:02d} | Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f}")

    total_time = time.time() - start_time
    sec_per_epoch = total_time / epochs

    # Test evaluation using best checkpoint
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

    print(f"[{name}] Completed in {total_time:.1f}s ({sec_per_epoch:.2f}s/epoch)")
    print(f"[{name}] >>> Test MSE: {test_mse:.4f} | Test MAE: {test_mae:.4f}")

    return {
        "params": total_params,
        "test_mse": test_mse,
        "test_mae": test_mae,
        "sec_per_epoch": sec_per_epoch,
    }


def run_etth1_head_to_head():
    print("=" * 75)
    print("ETTh1 REAL-WORLD HEAD-TO-HEAD BENCHMARK: GENERAL ML SEQUENCE EVALUATION")
    print("=" * 75)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Compute Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    seq_len = 96
    pred_len = 96
    batch_size = 32
    epochs = 5

    print(f"Lookback Horizon L: {seq_len} | Prediction Horizon H: {pred_len} | Batch Size: {batch_size}")
    train_loader, val_loader, test_loader, c_in = get_etth1_loaders(
        seq_len=seq_len, pred_len=pred_len, batch_size=batch_size
    )
    print(f"Channels (Variates): {c_in} | Train Batches: {len(train_loader)} | Test Batches: {len(test_loader)}")

    results = {}

    # 1. DLinear Baseline
    dlinear = DLinear(c_in=c_in, seq_len=seq_len, pred_len=pred_len)
    results["DLinear (AAAI 23)"] = train_and_eval_model(
        "DLinear", dlinear, train_loader, val_loader, test_loader, device, epochs=epochs, lr=1e-3
    )

    # 2. Standard SSM (Pure Dissipative Decay)
    std_ssm = StandardSSM(c_in=c_in, seq_len=seq_len, pred_len=pred_len, d_model=64, n_layers=2)
    results["Standard SSM"] = train_and_eval_model(
        "Standard SSM", std_ssm, train_loader, val_loader, test_loader, device, epochs=epochs, lr=1e-3
    )

    # 3. Contact-SSM (Ours: Geometric Contact Lie Algebra + Cayley + Fourier + RevIN + CI)
    contact_ssm = ContactSSMForecaster(
        c_in=c_in,
        seq_len=seq_len,
        pred_len=pred_len,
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
    results["Contact-SSM (Ours)"] = train_and_eval_model(
        "Contact-SSM (Ours)", contact_ssm, train_loader, val_loader, test_loader, device, epochs=epochs, lr=5e-4
    )

    # Print Summary Table
    print("\n" + "=" * 75)
    print(f"{'Model':<24} | {'Parameters':<10} | {'Test MSE':<10} | {'Test MAE':<10} | {'Speed (s/ep)':<10}")
    print("-" * 75)
    for model_name, res in results.items():
        print(
            f"{model_name:<24} | "
            f"{res['params']:<10,d} | "
            f"{res['test_mse']:<10.4f} | "
            f"{res['test_mae']:<10.4f} | "
            f"{res['sec_per_epoch']:<10.2f}"
        )
    print("=" * 75)


if __name__ == "__main__":
    run_etth1_head_to_head()
