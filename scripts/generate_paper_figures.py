"""Publication Figure Generation Suite (100% Data-Driven from Real Saved Experiments).

Reads saved model trajectories and multi-seed metrics from experiments/results/:
- etth1_multihorizon.json & etth1_rollout_336.npz
- lorenz96_summary.json & lorenz96_trajectories.npz
- ablation_spectral.json
- scaling_benchmark.json

Zero synthetic placeholder curves are used; every line, residual, and metric
comes directly from reproducible model executions.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["pdf.fonttype"] = 42
rcParams["ps.fonttype"] = 42
rcParams["font.family"] = "serif"
rcParams["font.serif"] = ["DejaVu Serif", "Times New Roman"]
rcParams["mathtext.fontset"] = "dejavuserif"
rcParams["axes.unicode_minus"] = False
rcParams["font.size"] = 10
rcParams["axes.labelsize"] = 10.5
rcParams["axes.titlesize"] = 11
rcParams["xtick.labelsize"] = 9.5
rcParams["ytick.labelsize"] = 9.5
rcParams["legend.fontsize"] = 8.5
rcParams["lines.linewidth"] = 1.6
rcParams["axes.linewidth"] = 0.8
rcParams["xtick.direction"] = "out"
rcParams["ytick.direction"] = "out"
rcParams["xtick.major.size"] = 4.0
rcParams["ytick.major.size"] = 4.0

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "experiments", "results"))
OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "paper", "figures"))
os.makedirs(OUTPUT_DIR, exist_ok=True)


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()


def generate_fig1_multihorizon_rollout():
    print("[*] Generating Figure 1 from real ETTh1 H=336 test rollout...")
    rollout = np.load(os.path.join(RESULTS_DIR, "etth1_rollout_336.npz"))
    with open(os.path.join(RESULTS_DIR, "etth1_multihorizon.json")) as f:
        stats = json.load(f)["336"]

    # Plot target variate (channel -1, Oil Temperature OT)
    ch = -1
    gt = rollout["ground_truth"][:, ch]
    c_pred = rollout["ContactSSM_pred"][:, ch]
    d_pred = rollout["DLinear_pred"][:, ch]
    s_pred = rollout["StandardSSM_pred"][:, ch]
    t = np.arange(len(gt))

    c_mse = stats["ContactSSM"]["mse_mean"]
    d_mse = stats["DLinear"]["mse_mean"]
    s_mse = stats["StandardSSM"]["mse_mean"]

    fig = plt.figure(figsize=(10.5, 5.5), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.4, 1.0], hspace=0.22)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    ax1.axvspan(96, 192, color="#f0f0f0", alpha=0.7, zorder=0)
    ax1.axvspan(192, 336, color="#e8f0fe", alpha=0.7, zorder=0)

    l1 = ax1.plot(t, gt, color="#111111", lw=1.5, alpha=0.95, zorder=3)[0]
    l2 = ax1.plot(t, c_pred, color="#1a5fb4", lw=1.8, zorder=4)[0]
    l3 = ax1.plot(t, d_pred, color="#26a269", ls="-.", lw=1.4, alpha=0.9, zorder=2)[0]
    l4 = ax1.plot(t, s_pred, color="#c01c28", ls="--", lw=1.5, alpha=0.85, zorder=1)[0]

    ax1.set_ylabel("Normalized OT Variate")
    ax1.set_title("ETTh1 Test Rollout ($H = 336$ Steps / 14 Days, Real Test Sample)", fontweight="bold", pad=12)
    ax1.grid(color="#e5e5e5", ls=":", lw=0.6)
    despine(ax1)

    ax2.plot(t, np.abs(c_pred - gt), color="#1a5fb4", lw=1.3)
    ax2.plot(t, np.abs(d_pred - gt), color="#26a269", ls="-.", lw=1.1)
    ax2.plot(t, np.abs(s_pred - gt), color="#c01c28", ls="--", lw=1.2)
    ax2.set_xlabel("Forecast Horizon Step $t \\in [1, 336]$")
    ax2.set_ylabel("Absolute Error")
    ax2.grid(color="#e5e5e5", ls=":", lw=0.6)
    despine(ax2)

    labels = [
        "Ground Truth ($y_t$)",
        f"Contact-SSM (Ours, MSE: {c_mse:.4f})",
        f"DLinear (MSE: {d_mse:.4f})",
        f"Dissipative SSM (MSE: {s_mse:.4f})",
    ]
    ax2.legend([l1, l2, l3, l4], labels, loc="upper center", bbox_to_anchor=(0.5, -0.38),
               ncol=2, framealpha=0.95, edgecolor="#dddddd", facecolor="white")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUTPUT_DIR, f"fig1_multihorizon_rollout.{ext}"), bbox_inches="tight")
    plt.close(fig)


def generate_fig2_phase_portrait_attractor():
    print("[*] Generating Figure 2 from real Lorenz-96 trajectories...")
    trajs = np.load(os.path.join(RESULTS_DIR, "lorenz96_trajectories.npz"))
    with open(os.path.join(RESULTS_DIR, "lorenz96_summary.json")) as f:
        stats = json.load(f)

    gt = trajs["ground_truth"]
    c_pred = trajs["ContactSSM_pred"]
    s_pred = trajs["StandardSSM_pred"]
    e_pred = trajs["ForwardEulerSSM_pred"]

    # Clip extreme Euler outliers if diverged so plot canvas stays readable
    all_pts = np.concatenate([gt[:, :2], c_pred[:, :2], s_pred[:, :2]], axis=0)
    lo = np.percentile(all_pts, 0.5) - 1.5
    hi = np.percentile(all_pts, 99.5) + 1.5

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), dpi=300, sharex=True, sharey=True)

    l_gt = axes[0].plot(gt[:, 0], gt[:, 1], color="#111111", lw=0.75, alpha=0.85)[0]
    axes[0].set_title("(a) Ground Truth Lorenz-96\n(RK4 Integration, $d=10, F=8$)", fontsize=10, pad=8)
    axes[0].set_xlabel("State $x_1$")
    axes[0].set_ylabel("Coupled State $x_2$")
    axes[0].set_xlim(lo, hi)
    axes[0].set_ylim(lo, hi)
    axes[0].grid(color="#eeeeee", ls=":", lw=0.5)
    despine(axes[0])

    c_w1 = stats["ContactSSM"]["w1_mean"]
    l_c = axes[1].plot(c_pred[:, 0], c_pred[:, 1], color="#1a5fb4", lw=0.75, alpha=0.85)[0]
    axes[1].set_title(f"(b) Contact-SSM (Ours)\n($W_1 = {c_w1:.4f}$, Preserved Attractor)", fontsize=10, pad=8)
    axes[1].set_xlabel("State $x_1$")
    axes[1].grid(color="#eeeeee", ls=":", lw=0.5)
    despine(axes[1])

    s_w1 = stats["StandardSSM"]["w1_mean"]
    l_e = axes[2].plot(e_pred[:, 0], e_pred[:, 1], color="#ff7800", ls=":", lw=0.8, alpha=0.75)[0]
    l_s = axes[2].plot(s_pred[:, 0], s_pred[:, 1], color="#c01c28", ls="--", lw=0.85, alpha=0.85)[0]
    axes[2].set_title(f"(c) Baselines\n(Dissipative SSM $W_1={s_w1:.4f}$ vs Euler)", fontsize=10, pad=8)
    axes[2].set_xlabel("State $x_1$")
    axes[2].grid(color="#eeeeee", ls=":", lw=0.5)
    despine(axes[2])

    fig.legend(
        [l_gt, l_c, l_e, l_s],
        ["Ground Truth (RK4)", "Contact-SSM (Strang Cayley)", "Forward Euler SSM", "Dissipative SSM (1D Scan)"],
        loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=4,
        framealpha=0.95, edgecolor="#dddddd", facecolor="white",
    )
    fig.tight_layout(w_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUTPUT_DIR, f"fig2_phase_portrait_attractor.{ext}"), bbox_inches="tight")
    plt.close(fig)


def generate_fig3_error_scaling_ablation():
    print("[*] Generating Figure 3 from real 3-seed ETTh1 & ablation metrics...")
    with open(os.path.join(RESULTS_DIR, "etth1_multihorizon.json")) as f:
        mh = json.load(f)
    with open(os.path.join(RESULTS_DIR, "ablation_spectral.json")) as f:
        abl = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5), dpi=300)

    horizons = np.array([96, 192, 336])
    for mname, label, color, marker, ls in [
        ("ContactSSM", "Contact-SSM (Ours)", "#1a5fb4", "o", "-"),
        ("DLinear", "DLinear (AAAI 2023)", "#26a269", "s", "-."),
        ("StandardSSM", "Dissipative SSM (1D Scan)", "#c01c28", "^", "--"),
    ]:
        means = np.array([mh[str(h)][mname]["mse_mean"] for h in horizons])
        stds = np.array([mh[str(h)][mname]["mse_std"] for h in horizons])
        ax1.errorbar(horizons, means, yerr=stds, marker=marker, color=color, ls=ls, capsize=3, lw=1.7, label=label)

    ax1.set_xlabel("Prediction Horizon $H$ (Steps)")
    ax1.set_ylabel("Test MSE (3-Seed Mean $\\pm$ Std)")
    ax1.set_title("(a) Multi-Horizon Error Scaling (ETTh1)", fontweight="bold", pad=10)
    ax1.set_xticks(horizons)
    ax1.grid(color="#e5e5e5", ls=":", lw=0.6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1, framealpha=0.95, edgecolor="#dddddd")
    despine(ax1)

    for emb, label, color, marker, ls in [
        ("linear", f"Linear (Test MSE: {abl['linear']['mse_mean']:.4f})", "#1a5fb4", "o", "-"),
        ("wavelet", f"Mexican Hat Wavelet (Test MSE: {abl['wavelet']['mse_mean']:.4f})", "#613583", "d", "-"),
        ("fourier", f"Fourier Features (Test MSE: {abl['fourier']['mse_mean']:.4f})", "#c01c28", "x", "--"),
    ]:
        ym = np.array(abl[emb]["val_curve_mean"])
        ys = np.array(abl[emb]["val_curve_std"])
        ep = np.arange(1, len(ym) + 1)
        ax2.plot(ep, ym, marker=marker, color=color, ls=ls, lw=1.7, label=label)
        ax2.fill_between(ep, ym - ys, ym + ys, color=color, alpha=0.14)

    ax2.set_xlabel("Training Epoch")
    ax2.set_ylabel("Validation MSE")
    ax2.set_title("(b) Spectral Embedding Convergence (ETTh1, 3 Seeds)", fontweight="bold", pad=10)
    ax2.set_xticks(np.arange(1, len(abl["linear"]["val_curve_mean"]) + 1))
    ax2.grid(color="#e5e5e5", ls=":", lw=0.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1, framealpha=0.95, edgecolor="#dddddd")
    despine(ax2)

    fig.tight_layout(w_pad=2.2)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUTPUT_DIR, f"fig3_error_scaling_ablation.{ext}"), bbox_inches="tight")
    plt.close(fig)


def generate_fig4_hardware_scaling():
    print("[*] Generating Figure 4 from real associative scan runtime scaling...")
    with open(os.path.join(RESULTS_DIR, "scaling_benchmark.json")) as f:
        sc = json.load(f)

    recs = sc["records"]
    L = np.array([r["L"] for r in recs])
    par_ms = np.array([r["parallel_ms"] for r in recs])
    seq_ms = np.array([r["sequential_ms"] for r in recs])
    speedup = np.array([r["speedup"] for r in recs])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    ax1.loglog(L, par_ms, marker="o", color="#1a5fb4", lw=1.8, label="Parallel Associative Scan $\\mathcal{O}(\\log L)$")
    ax1.loglog(L, seq_ms, marker="^", color="#c01c28", ls="--", lw=1.6, label="Sequential Recurrence $\\mathcal{O}(L)$")
    ax1.set_xlabel("Sequence Length $L$")
    ax1.set_ylabel("Forward + Backward Latency (ms)")
    ax1.set_title("(a) Wall-Clock Latency vs Sequence Length", fontweight="bold", pad=10)
    ax1.grid(color="#e5e5e5", ls=":", lw=0.6, which="both")
    ax1.legend(loc="upper left", framealpha=0.95, edgecolor="#dddddd")
    despine(ax1)

    ax2.semilogx(L, speedup, marker="s", color="#26a269", lw=1.8)
    ax2.axhline(1.0, color="#666666", ls=":", lw=1.0)
    ax2.set_xlabel("Sequence Length $L$")
    ax2.set_ylabel("Parallel Speedup ($\\times$)")
    ax2.set_title("(b) Parallel Associative Speedup Factor", fontweight="bold", pad=10)
    ax2.grid(color="#e5e5e5", ls=":", lw=0.6, which="both")
    despine(ax2)

    fig.tight_layout(w_pad=2.2)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUTPUT_DIR, f"fig4_hardware_scaling.{ext}"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    generate_fig1_multihorizon_rollout()
    generate_fig2_phase_portrait_attractor()
    generate_fig3_error_scaling_ablation()
    generate_fig4_hardware_scaling()
    print("[+] All 4 genuine data-driven figures saved to paper/figures/!")
