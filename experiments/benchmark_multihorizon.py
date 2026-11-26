"""Multi-Horizon Long-Range Benchmark on ETTh1 (H in {96, 192, 336}, 3 Seeds).

Evaluates:
1. DLinear (AAAI 2023)
2. StandardSSM (Dissipative diagonal 1D associative-scan SSM)
3. ContactSSMForecaster (Full (q, p, s) Strang Contact-Cayley SSM)

Saves genuine 3-seed metrics and real H=336 test rollout trajectories for figures.
"""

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
from contact_ssm.models.baselines import DLinear, StandardSSM


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_and_eval(model, train_loader, val_loader, test_loader, device, epochs=6, lr=5e-4):
    model.to(device)
    criterion = nn.MSELoss()
    mae_criterion = nn.L1Loss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_state = None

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
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                val_loss += criterion(model(bx), by).item()
        val_loss /= len(val_loader)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    test_mse, test_mae = 0.0, 0.0
    sample_pred, sample_true = None, None
    with torch.no_grad():
        for idx, (bx, by) in enumerate(test_loader):
            bx, by = bx.to(device), by.to(device)
            pred = model(bx)
            test_mse += criterion(pred, by).item()
            test_mae += mae_criterion(pred, by).item()
            if idx == 0:
                sample_pred = pred[0].cpu().numpy()
                sample_true = by[0].cpu().numpy()

    return test_mse / len(test_loader), test_mae / len(test_loader), sample_pred, sample_true


def run_multihorizon_benchmarks():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 75)
    print(f"ETTh1 MULTI-HORIZON BENCHMARK (H in {{96, 192, 336}}, 3 Seeds, Device: {device})")
    print("=" * 75)

    seq_len = 96
    horizons = [96, 192, 336]
    batch_size = 128
    epochs = 5
    seeds = [42, 43, 44]

    summary = {}
    rollout_336 = {}

    for H in horizons:
        print(f"\n### HORIZON H = {H} ###", flush=True)
        train_loader, val_loader, test_loader, c_in = get_etth1_loaders(
            seq_len=seq_len, pred_len=H, batch_size=batch_size
        )

        models_cfg = ["DLinear", "StandardSSM", "ContactSSM"]
        per_model = {m: {"mse": [], "mae": []} for m in models_cfg}

        for seed in seeds:
            for mname in models_cfg:
                set_seed(seed)
                if mname == "DLinear":
                    model = DLinear(c_in=c_in, seq_len=seq_len, pred_len=H)
                    lr = 1e-3
                elif mname == "StandardSSM":
                    model = StandardSSM(c_in=c_in, seq_len=seq_len, pred_len=H, d_model=32, d_state=16, n_layers=1)
                    lr = 1e-3
                else:
                    model = ContactSSMForecaster(
                        c_in=c_in, seq_len=seq_len, pred_len=H,
                        d_model=32, d_state=16, n_layers=1,
                        embedding_type="linear", use_revin=True, channel_independence=True, dropout=0.05,
                    )
                    lr = 1e-3

                mse, mae, sp, st = train_and_eval(model, train_loader, val_loader, test_loader, device, epochs=epochs, lr=lr)
                per_model[mname]["mse"].append(mse)
                per_model[mname]["mae"].append(mae)
                print(f"  [H={H} | Seed {seed} | {mname:<11}] MSE: {mse:.4f} | MAE: {mae:.4f}")

                if H == 336 and seed == 42:
                    rollout_336["ground_truth"] = st
                    rollout_336[f"{mname}_pred"] = sp

        summary[str(H)] = {}
        for mname in models_cfg:
            mses, maes = per_model[mname]["mse"], per_model[mname]["mae"]
            summary[str(H)][mname] = {
                "mse_mean": float(np.mean(mses)), "mse_std": float(np.std(mses)),
                "mae_mean": float(np.mean(maes)), "mae_std": float(np.std(maes)),
                "mses": mses, "maes": maes,
            }
            s = summary[str(H)][mname]
            print(f"  >>> Summary H={H} {mname:<11}: MSE={s['mse_mean']:.4f}+/-{s['mse_std']:.4f}, MAE={s['mae_mean']:.4f}+/-{s['mae_std']:.4f}")

    os.makedirs("experiments/results", exist_ok=True)
    np.savez("experiments/results/etth1_rollout_336.npz", **rollout_336)
    with open("experiments/results/etth1_multihorizon.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("[+] Saved experiments/results/etth1_multihorizon.json and etth1_rollout_336.npz")


if __name__ == "__main__":
    run_multihorizon_benchmarks()
