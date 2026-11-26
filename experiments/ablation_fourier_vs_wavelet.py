"""Spectral Encoding Ablation Suite: Linear vs Mexican Hat Wavelet vs Fourier on ETTh1 (3 Seeds)."""

import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.benchmark_loader import get_etth1_loaders
from contact_ssm.models.forecaster import ContactSSMForecaster


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_ablation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len, pred_len, batch_size, epochs = 96, 96, 128, 5
    seeds = [42, 43, 44]
    train_loader, val_loader, test_loader, c_in = get_etth1_loaders(seq_len=seq_len, pred_len=pred_len, batch_size=batch_size)

    configs = ["linear", "wavelet", "fourier"]
    results = {c: {"mse": [], "mae": [], "val_curves": []} for c in configs}

    for emb in configs:
        print(f"\n=== Embedding Ablation: {emb} ===", flush=True)
        for seed in seeds:
            set_seed(seed)
            model = ContactSSMForecaster(
                c_in=c_in, seq_len=seq_len, pred_len=pred_len,
                d_model=32, d_state=16, n_layers=1,
                embedding_type=emb, num_basis=16, basis_scale=1.0,
                use_revin=True, channel_independence=True, dropout=0.05,
            ).to(device)

            criterion, mae_criterion = nn.MSELoss(), nn.L1Loss()
            optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

            best_val, best_state = float("inf"), None
            val_curve = []
            for ep in range(1, epochs + 1):
                model.train()
                for bx, by in train_loader:
                    bx, by = bx.to(device), by.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(bx), by)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                scheduler.step()

                model.eval()
                val_loss = sum(criterion(model(bx.to(device)), by.to(device)).item() for bx, by in val_loader) / len(val_loader)
                val_curve.append(val_loss)
                if val_loss < best_val:
                    best_val = val_loss
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()
            test_mse, test_mae = 0.0, 0.0
            with torch.no_grad():
                for bx, by in test_loader:
                    bx, by = bx.to(device), by.to(device)
                    pred = model(bx)
                    test_mse += criterion(pred, by).item()
                    test_mae += mae_criterion(pred, by).item()
            test_mse /= len(test_loader)
            test_mae /= len(test_loader)
            results[emb]["mse"].append(test_mse)
            results[emb]["mae"].append(test_mae)
            results[emb]["val_curves"].append(val_curve)
            print(f"  [{emb:<7} | Seed {seed}] Test MSE: {test_mse:.4f} | Test MAE: {test_mae:.4f}")

    summary = {}
    for emb in configs:
        curves = np.array(results[emb]["val_curves"])
        summary[emb] = {
            "mse_mean": float(np.mean(results[emb]["mse"])), "mse_std": float(np.std(results[emb]["mse"])),
            "mae_mean": float(np.mean(results[emb]["mae"])), "mae_std": float(np.std(results[emb]["mae"])),
            "val_curve_mean": curves.mean(axis=0).tolist(),
            "val_curve_std": curves.std(axis=0).tolist(),
        }

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/ablation_spectral.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n[+] Saved experiments/results/ablation_spectral.json")


if __name__ == "__main__":
    run_ablation()
