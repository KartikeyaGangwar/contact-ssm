"""Cross-Dataset Benchmark Suite on ETTh2 & ETTm1 (L=96, H=96, 3 Seeds)."""

import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.benchmark_loader import StandardBenchmarkDataset
from contact_ssm.models.forecaster import ContactSSMForecaster
from contact_ssm.models.baselines import DLinear, StandardSSM


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_dataset_loaders(csv_path, seq_len=96, pred_len=96, batch_size=64):
    train_ds = StandardBenchmarkDataset(csv_path, split="train", seq_len=seq_len, pred_len=pred_len)
    scaler = (train_ds.mean, train_ds.std)
    val_ds = StandardBenchmarkDataset(csv_path, split="val", seq_len=seq_len, pred_len=pred_len, scaler=scaler)
    test_ds = StandardBenchmarkDataset(csv_path, split="test", seq_len=seq_len, pred_len=pred_len, scaler=scaler)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        train_ds.data.shape[1],
    )


def train_and_eval(model, train_loader, val_loader, test_loader, device, epochs=6, lr=5e-4):
    model.to(device)
    criterion, mae_criterion = nn.MSELoss(), nn.L1Loss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    best_val, best_state = float("inf"), None

    for _ in range(epochs):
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
    return test_mse / len(test_loader), test_mae / len(test_loader)


def run_general_benchmarks():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = ["ETTh2", "ETTm1"]
    seeds = [42, 43, 44]
    seq_len, pred_len, epochs = 96, 96, 5

    all_results = {}
    for ds_name in datasets:
        batch_size = 256 if ds_name.startswith("ETTm") else 128
        print(f"\n=== DATASET: {ds_name} (L=96, H=96, bs={batch_size}) ===", flush=True)
        train_loader, val_loader, test_loader, c_in = get_dataset_loaders(
            f"data/datasets/{ds_name}.csv", seq_len=seq_len, pred_len=pred_len, batch_size=batch_size
        )
        models = ["DLinear", "StandardSSM", "ContactSSM_Linear", "ContactSSM_Wavelet"]
        ds_res = {m: {"mse": [], "mae": []} for m in models}

        for seed in seeds:
            for mname in models:
                set_seed(seed)
                if mname == "DLinear":
                    model, lr = DLinear(c_in=c_in, seq_len=seq_len, pred_len=pred_len), 1e-3
                elif mname == "StandardSSM":
                    model, lr = StandardSSM(c_in=c_in, seq_len=seq_len, pred_len=pred_len, d_model=32, d_state=16, n_layers=1), 1e-3
                elif mname == "ContactSSM_Linear":
                    model, lr = ContactSSMForecaster(
                        c_in=c_in, seq_len=seq_len, pred_len=pred_len, d_model=32, d_state=16, n_layers=1,
                        embedding_type="linear", use_revin=True, channel_independence=True, dropout=0.05,
                    ), 1e-3
                else:
                    model, lr = ContactSSMForecaster(
                        c_in=c_in, seq_len=seq_len, pred_len=pred_len, d_model=32, d_state=16, n_layers=1,
                        embedding_type="wavelet", num_basis=16, basis_scale=1.0, use_revin=True, channel_independence=True, dropout=0.05,
                    ), 1e-3

                mse, mae = train_and_eval(model, train_loader, val_loader, test_loader, device, epochs=epochs, lr=lr)
                ds_res[mname]["mse"].append(mse)
                ds_res[mname]["mae"].append(mae)
                print(f"  [{ds_name} | Seed {seed} | {mname:<18}] MSE: {mse:.4f} | MAE: {mae:.4f}")

        all_results[ds_name] = {}
        for mname in models:
            mses, maes = ds_res[mname]["mse"], ds_res[mname]["mae"]
            all_results[ds_name][mname] = {
                "mse_mean": float(np.mean(mses)), "mse_std": float(np.std(mses)),
                "mae_mean": float(np.mean(maes)), "mae_std": float(np.std(maes)),
                "mses": mses, "maes": maes,
            }

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/general_benchmarks.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\n[+] Saved experiments/results/general_benchmarks.json")


if __name__ == "__main__":
    run_general_benchmarks()
