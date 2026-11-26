"""Lorenz-96 Spatiotemporal Chaos Autonomous Rollout Benchmark (3 Seeds).

Trains 8-step closed-loop predictors (lookback L=32 -> horizon 8) on Lorenz-96
(d=10, F=8.0, dt=0.05) and executes autonomous 320-step (40-iteration) closed-loop
rollouts on an unseen chaotic test trajectory.

Evaluates:
1. ForwardEulerSSM (Non-symplectic Euler discretization)
2. StandardSSM (Matched 1D associative-scan dissipative SSM)
3. DLinear (AAAI 2023 trend-seasonal linear decomposition)
4. ContactSSMForecaster (Full (q, p, s) Strang Contact-Cayley SSM)

Saves genuine 3-seed metrics (ShortMSE@16, Rollout W1, SWD, Variance Ratio)
and real 320-step phase trajectories to experiments/results/.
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

from contact_ssm.models.forecaster import ContactSSMForecaster
from contact_ssm.models.baselines import DLinear, StandardSSM, ForwardEulerSSM
from contact_ssm.ops.metrics import marginal_wasserstein_distance, sliced_wasserstein_distance
from data.synthetic_chaotic import get_lorenz96_loaders, generate_lorenz96


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def autonomous_rollout(model: nn.Module, seed_window: np.ndarray, total_steps: int = 320, pred_step: int = 8) -> np.ndarray:
    buf = torch.tensor(seed_window, dtype=torch.float32).unsqueeze(0)
    preds = []
    model.eval()
    with torch.no_grad():
        for _ in range(total_steps // pred_step):
            nxt = model(buf)
            preds.append(nxt.squeeze(0).numpy())
            buf = torch.cat([buf[:, pred_step:, :], nxt], dim=1)
    return np.concatenate(preds, axis=0)


def train_model(model, train_loader, val_loader, epochs=8, lr=1e-3):
    criterion = nn.MSELoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    best_val, best_state = float("inf"), None

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()
        model.eval()
        val_loss = sum(criterion(model(bx), by).item() for bx, by in val_loader) / len(val_loader)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model


def run_lorenz96_benchmark():
    print("=" * 75, flush=True)
    print("LORENZ-96 AUTONOMOUS CHAOTIC ROLLOUT BENCHMARK (3 Seeds, 320 Steps)")
    print("=" * 75, flush=True)

    seeds = [42, 43, 44]
    d_vars, seq_len, pred_step, batch_size, epochs = 10, 32, 8, 128, 8
    rollout_steps = 320

    model_names = ["ForwardEulerSSM", "StandardSSM", "DLinear", "ContactSSM"]
    agg = {m: [] for m in model_names}
    saved_trajs = {}

    for seed in seeds:
        print(f"\n--- Seed {seed} ---", flush=True)
        set_seed(seed)
        train_loader, val_loader, mean, std = get_lorenz96_loaders(
            seq_len=seq_len, pred_len=pred_step, batch_size=batch_size, d=d_vars
        )
        # Generate an independent unseen test trajectory for continuous closed-loop rollout
        raw_test = generate_lorenz96(num_steps=1000, d=d_vars, f=8.0, dt=0.05)
        test_norm = (raw_test - mean) / std
        gt_norm = test_norm[seq_len : seq_len + rollout_steps]
        gt_phys = raw_test[seq_len : seq_len + rollout_steps]

        builders = {
            "ForwardEulerSSM": lambda: ForwardEulerSSM(
                c_in=d_vars, seq_len=seq_len, pred_len=pred_step, d_model=48, d_state=24, n_layers=2,
                use_revin=False, channel_independence=False,
            ),
            "StandardSSM": lambda: StandardSSM(
                c_in=d_vars, seq_len=seq_len, pred_len=pred_step, d_model=48, d_state=24, n_layers=2,
                use_revin=False, channel_independence=False,
            ),
            "DLinear": lambda: DLinear(c_in=d_vars, seq_len=seq_len, pred_len=pred_step),
            "ContactSSM": lambda: ContactSSMForecaster(
                c_in=d_vars, seq_len=seq_len, pred_len=pred_step,
                d_model=48, d_state=24, n_layers=2, gamma_max=0.1,
                embedding_type="linear", use_revin=False, channel_independence=False, dropout=0.05,
            ),
        }

        for mname in model_names:
            set_seed(seed)
            model = train_model(builders[mname](), train_loader, val_loader, epochs=epochs, lr=1e-3)
            pred_norm = autonomous_rollout(model, test_norm[:seq_len], total_steps=rollout_steps, pred_step=pred_step)

            w1 = marginal_wasserstein_distance(torch.tensor(pred_norm), torch.tensor(gt_norm)).item()
            torch.manual_seed(0)
            swd = sliced_wasserstein_distance(torch.tensor(pred_norm), torch.tensor(gt_norm), num_projections=64).item()
            short_mse = float(np.mean((pred_norm[:16] - gt_norm[:16]) ** 2))
            std_ratio = float(pred_norm.std() / (gt_norm.std() + 1e-8))

            rec = {"short_mse": short_mse, "w1": w1, "swd": swd, "std_ratio": std_ratio}
            agg[mname].append(rec)
            print(
                f"  [{mname:<16}] ShortMSE@16: {short_mse:.4f} | W1: {w1:.4f} | SWD: {swd:.4f} | StdRatio: {std_ratio:.3f}",
                flush=True,
            )

            if seed == 42:
                saved_trajs["ground_truth"] = gt_phys
                saved_trajs[f"{mname}_pred"] = pred_norm * std + mean

    summary = {}
    print("\n" + "=" * 75)
    print("3-SEED SUMMARY ON LORENZ-96 (320-Step Autonomous Rollout)")
    print("=" * 75)
    for mname in model_names:
        summary[mname] = {}
        for k in ("short_mse", "w1", "swd", "std_ratio"):
            vals = [r[k] for r in agg[mname]]
            summary[mname][f"{k}_mean"] = float(np.mean(vals))
            summary[mname][f"{k}_std"] = float(np.std(vals))
        summary[mname]["per_seed"] = agg[mname]
        s = summary[mname]
        print(
            f"{mname:<16} | ShortMSE: {s['short_mse_mean']:.4f}+/-{s['short_mse_std']:.4f} | "
            f"W1: {s['w1_mean']:.4f}+/-{s['w1_std']:.4f} | StdRatio: {s['std_ratio_mean']:.3f}+/-{s['std_ratio_std']:.3f}"
        )

    os.makedirs("experiments/results", exist_ok=True)
    np.savez("experiments/results/lorenz96_trajectories.npz", **saved_trajs)
    with open("experiments/results/lorenz96_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("[+] Saved experiments/results/lorenz96_summary.json and lorenz96_trajectories.npz")


if __name__ == "__main__":
    run_lorenz96_benchmark()
