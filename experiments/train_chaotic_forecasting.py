"""Train and Evaluate Contact-SSM on Lorenz-96 Chaotic Forecasting.

Benchmark:
- System: Lorenz-96 (d=10 variables, F=8.0 forced chaos)
- Lookback Horizon: 96 steps
- Prediction Horizon: 96 steps
- Metrics: MSE, MAE, Energy Drift / Invariance
"""

import sys
import os
import time
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from contact_ssm.models.forecaster import ContactSSMForecaster
from contact_ssm.ops.metrics import marginal_wasserstein_distance, sliced_wasserstein_distance
from data.synthetic_chaotic import get_lorenz96_loaders


def train_contact_ssm():
    print("=" * 70)
    print("CONTACT-SSM: LORENZ-96 SPATIOTEMPORAL CHAOS BENCHMARK")
    print("  + Multi-Scale Fourier Feature Embedding (CPA-SHNN)")
    print("  + 1-Wasserstein & Sliced Optimal Transport Metrics")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training on compute device: {device}")

    # Dataset params
    d_vars = 10
    seq_len = 96
    pred_len = 96
    batch_size = 32

    print(f"[*] Generating Lorenz-96 chaotic dataset (d={d_vars}, F=8.0)...")
    train_loader, val_loader, mean, std = get_lorenz96_loaders(
        seq_len=seq_len,
        pred_len=pred_len,
        batch_size=batch_size,
        d=d_vars,
    )
    print(f"[*] Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # Initialize Contact-SSM with Multi-Scale Fourier Embedding
    model = ContactSSMForecaster(
        c_in=d_vars,
        seq_len=seq_len,
        pred_len=pred_len,
        d_model=64,
        d_state=32,
        n_layers=3,
        gamma_max=0.5,
        use_fourier=True,
        num_fourier=16,
        fourier_scale=0.5,
        dropout=0.05,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[*] Model Architecture: 3-Layer ContactSSM (Parameters: {total_params:,})")

    criterion = nn.MSELoss()
    mae_criterion = nn.L1Loss()
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 8
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    print("\n--- Starting Training Run (Parallel Associative Scan) ---")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0

        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)

            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_train_loss += loss.item()

        scheduler.step()
        avg_train_loss = total_train_loss / len(train_loader)

        # Validation evaluation: MSE, MAE, and Wasserstein-1 Attractor Distance
        model.eval()
        val_mse = 0.0
        val_mae = 0.0
        val_w1 = 0.0
        val_swd = 0.0

        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                val_mse += criterion(pred, by).item()
                val_mae += mae_criterion(pred, by).item()
                val_w1 += marginal_wasserstein_distance(pred, by).item()
                val_swd += sliced_wasserstein_distance(pred, by, num_projections=64).item()

        avg_val_mse = val_mse / len(val_loader)
        avg_val_mae = val_mae / len(val_loader)
        avg_val_w1 = val_w1 / len(val_loader)
        avg_val_swd = val_swd / len(val_loader)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train MSE: {avg_train_loss:.4f} | "
            f"Val MSE: {avg_val_mse:.4f} | "
            f"Val W1: {avg_val_w1:.4f} | "
            f"Val SWD: {avg_val_swd:.4f}"
        )

    total_elapsed = time.time() - start_time
    print(f"\n[*] Training Complete in {total_elapsed:.2f} seconds!")
    print(f"[*] Final 96-Step Chaotic Rollout Val MSE: {avg_val_mse:.4f}")
    print(f"[*] Final 96-Step Chaotic Rollout Val MAE: {avg_val_mae:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    train_contact_ssm()
