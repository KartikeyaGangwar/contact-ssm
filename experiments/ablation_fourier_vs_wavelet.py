"""Spectral Ablation Suite: Fourier vs Mexican Hat Wavelet on ETTh1.

Directly tests the thesis hypothesis:
Does the Mexican Hat (Ricker) Wavelet (-nabla^2 Gaussian Poisson kernel)
outperform Fourier Features in Time-Series by eliminating Gibbs ringing
and localizing sharp non-stationary shocks?

Ablation Models:
1. Contact-SSM + Mexican Hat Wavelet Embedding (Ours - New)
2. Contact-SSM + Multi-Scale Fourier Embedding
3. Contact-SSM + Standard Linear Embedding (No spectral expansion)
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

        print(f"  [{name}] Epoch {epoch:02d}/{epochs:02d} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

    total_time = time.time() - start_time
    sec_per_epoch = total_time / epochs

    # Test evaluation with best checkpoint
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

    print(f"[{name}] >>> Test MSE: {test_mse:.4f} | Test MAE: {test_mae:.4f} (Time: {total_time:.1f}s)")

    return {
        "params": total_params,
        "test_mse": test_mse,
        "test_mae": test_mae,
        "sec_per_epoch": sec_per_epoch,
    }


def run_spectral_ablation():
    print("=" * 75)
    print("SPECTRAL ENCODING ABLATION: FOURIER vs MEXICAN HAT WAVELET vs LINEAR")
    print("=" * 75)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    seq_len = 96
    pred_len = 96
    batch_size = 32
    epochs = 5

    train_loader, val_loader, test_loader, c_in = get_etth1_loaders(
        seq_len=seq_len, pred_len=pred_len, batch_size=batch_size
    )

    results = {}

    # 1. Contact-SSM with Mexican Hat Wavelet (Laplacian of Gaussian)
    print("\n[Ablation 1] Contact-SSM with Mexican Hat (Ricker) Wavelet Embedding")
    wavelet_model = ContactSSMForecaster(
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
    results["Mexican Hat Wavelet (Ours)"] = train_and_eval(
        "Mexican Hat", wavelet_model, train_loader, val_loader, test_loader, device, epochs=epochs
    )

    # 2. Contact-SSM with Multi-Scale Fourier Features
    print("\n[Ablation 2] Contact-SSM with Multi-Scale Fourier Embedding")
    fourier_model = ContactSSMForecaster(
        c_in=c_in,
        seq_len=seq_len,
        pred_len=pred_len,
        d_model=64,
        d_state=32,
        n_layers=2,
        embedding_type="fourier",
        num_basis=16,
        basis_scale=0.5,
        use_revin=True,
        channel_independence=True,
        dropout=0.05,
    )
    results["Fourier Features"] = train_and_eval(
        "Fourier", fourier_model, train_loader, val_loader, test_loader, device, epochs=epochs
    )

    # 3. Contact-SSM with Standard Linear Embedding
    print("\n[Ablation 3] Contact-SSM with Pure Linear Embedding (No Spectral Expansion)")
    linear_model = ContactSSMForecaster(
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
    results["Linear (No Expansion)"] = train_and_eval(
        "Linear", linear_model, train_loader, val_loader, test_loader, device, epochs=epochs
    )

    # Print Summary Ablation Table
    print("\n" + "=" * 75)
    print("FINAL SPECTRAL ABLATION COMPARISON TABLE (ETTh1, L=96, H=96)")
    print("=" * 75)
    print(f"{'Embedding Mode':<30} | {'Test MSE':<12} | {'Test MAE':<12} | {'Params':<10}")
    print("-" * 75)
    for name, res in results.items():
        print(
            f"{name:<30} | "
            f"{res['test_mse']:<12.4f} | "
            f"{res['test_mae']:<12.4f} | "
            f"{res['params']:<10,d}"
        )
    print("=" * 75)


if __name__ == "__main__":
    run_spectral_ablation()
