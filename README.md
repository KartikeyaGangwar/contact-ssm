# Contact-SSM: Conformal Contact State-Space Models via Strang Contact-Cayley Splitting

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24377514.svg)](https://doi.org/10.5281/zenodo.24377514)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Preprint: Zenodo](https://img.shields.io/badge/Preprint-Zenodo-024dad.svg)](https://zenodo.org/records/24377514)

> **Conformal Contact State-Space Models via Strang Contact-Cayley Splitting for Long-Horizon Dynamical Sequence Modeling**  
> **Author:** Kartikeya Gangwar (Department of Mathematics, University of Delhi)  
> **Status:** Submitted / Under Review at *Neurocomputing* (Elsevier, Q1; Ms. Ref. No. `NEUCOM-D-26-28963`) | [Manuscript PDF](paper/neurocomputing_manuscript.pdf)  
> **Contact:** `kartikeyagangwar@proton.me` | [GitHub](https://github.com/KartikeyaGangwar) | [ORCID: 0009-0009-1973-7532](https://orcid.org/0009-0009-1973-7532) | [Zenodo DOI: 10.5281/zenodo.24377514](https://doi.org/10.5281/zenodo.24377514)

---

## Overview & Mathematical Architecture

**Contact-SSM** formulates continuous-time state-space sequence models on odd-dimensional contact Hamiltonian manifolds $\mathcal{M} = \mathbb{R}^{2d+1}$ with full Darboux coordinates $\mathbf{z}_t = (\mathbf{q}_t, \mathbf{p}_t, s_t) \in \mathbb{R}^{2d+1}$ and canonical contact $1$-form $\alpha = ds - \mathbf{p}^T d\mathbf{q}$:

1. **Full $(q, p, s)$ Contact State Propagation:** Every `ContactSSMBlock` evolves phase coordinates $(\mathbf{q}_t, \mathbf{p}_t)$ alongside the midpoint-Lagrangian-driven contact action coordinate $s_t$.
2. **Symmetric Strang Contact-Cayley Splitting:** Factorizes the continuous flow $\mathfrak{sp}(2d, \mathbb{R}) \oplus \mathbb{R}$ as $\mathbf{\Psi}_{\mathrm{Strang}}(\Delta t) = \mathbf{D}(\Delta t/2) \circ \mathbf{\Psi}_0(\Delta t) \circ \mathbf{D}(\Delta t/2)$:
   * Eliminates the $\mathcal{O}(\gamma \Delta t^3)$ conformal defect of unsplit midpoint integrators ($8.40 \times 10^{-6} \to 2.22 \times 10^{-16}$).
   * Preserves $\mathbf{\Psi}_{\mathrm{Strang}}^*\alpha = e^{-\gamma\Delta t}\alpha$ identically to machine precision (`float64` `jacrev` verification: $2.22 \times 10^{-16}$ dissipative, $6.66 \times 10^{-16}$ conservative).
   * Preserves symplectic 2-form ($|\det(\mathbf{\Phi}_0)-1| = 4.44 \times 10^{-16}$) and $10{,}000$-step harmonic oscillator energy ($\le 4.50 \times 10^{-13}$ drift).
3. **Two-Level Block-Parallel Associative Scan ($\mathcal{O}(\log L)$ Depth):** Evaluates $(q, p)$ via a $2\times 2$ associative scan and $s$ via a $1\mathrm{D}$ associative scan using intra/inter-chunk block reduction (`chunk_size=16`), achieving a **$34.51\times$ wall-clock speedup** at $L=4096$ ($442.75\,\mathrm{ms}$ vs.\ $15{,}279.49\,\mathrm{ms}$) with $7.99 \times 10^{-15}$ equivalence to sequential recurrence.

---

## Verified 3-Seed Experimental Results (`{42, 43, 44}`)

### 1. Autonomous Lorenz-96 Chaotic Rollout ($d=10, F=8.0, 320$ Closed-Loop Steps)

| Model Architecture | ShortMSE@16 ↓ | $W_1$ ↓ | SWD ↓ | Std Ratio ($\to 1.0$) |
| :--- | :---: | :---: | :---: | :---: |
| DLinear | $0.5729 \pm 0.1674$ | $0.7958 \pm 0.0178$ | $0.7707 \pm 0.0108$ | $0.123 \pm 0.011$ |
| Dissipative SSM (`1D` Scan) | $0.4537 \pm 0.3572$ | $0.2885 \pm 0.0405$ | $0.2847 \pm 0.0491$ | $0.862 \pm 0.040$ |
| Forward Euler SSM | $0.3178 \pm 0.2001$ | $0.2582 \pm 0.0199$ | $0.2645 \pm 0.0285$ | $0.872 \pm 0.037$ |
| **Contact-SSM (Ours)** | **$0.2666 \pm 0.1178$** | **$0.2128 \pm 0.0185$** | **$0.2230 \pm 0.0207$** | **$0.880 \pm 0.018$** |

### 2. Multi-Horizon Forecasting on ETTh1 ($L=96$)

| Horizon $H$ | Metric | DLinear | Dissipative SSM (`1D` Scan) | **Contact-SSM (Ours)** |
| :---: | :---: | :---: | :---: | :---: |
| **96** | MSE / MAE | $0.3942 \pm 0.0001$ / $0.4059$ | $0.4000 \pm 0.0052$ / $0.4043$ | **$0.3880 \pm 0.0013$** / **$0.4037$** |
| **192** | MSE / MAE | $0.4453 \pm 0.0005$ / $0.4376$ | $0.4478 \pm 0.0022$ / **$0.4317$** | **$0.4440 \pm 0.0043$** / $0.4324$ |
| **336** | MSE / MAE | $0.4877 \pm 0.0006$ / $0.4632$ | $0.4900 \pm 0.0039$ / **$0.4523$** | **$0.4800 \pm 0.0038$** / $0.4534$ |

### 3. Cross-Dataset Generalization ($L=96, H=96$)

| Model Architecture | ETTh2 MSE ↓ | ETTh2 MAE ↓ | ETTm1 MSE ↓ | ETTm1 MAE ↓ |
| :--- | :---: | :---: | :---: | :---: |
| DLinear | $0.3343 \pm 0.0017$ | $0.3890 \pm 0.0022$ | $0.3439 \pm 0.0003$ | $0.3712 \pm 0.0001$ |
| Dissipative SSM (`1D` Scan) | $0.2996 \pm 0.0014$ | **$0.3446 \pm 0.0003$** | **$0.3281 \pm 0.0014$** | **$0.3602 \pm 0.0016$** |
| Contact-SSM (Wavelet) | $0.3043 \pm 0.0001$ | $0.3517 \pm 0.0007$ | $0.3454 \pm 0.0075$ | $0.3748 \pm 0.0040$ |
| **Contact-SSM (Linear)** | **$0.2983 \pm 0.0018$** | $0.3456 \pm 0.0008$ | $0.3345 \pm 0.0033$ | $0.3678 \pm 0.0019$ |

---

## Visualizations (100% Generated from Saved Model Rollouts)

![Figure 1: ETTh1 H=336 Test Rollout](paper/figures/fig1_multihorizon_rollout.png)
![Figure 2: Lorenz-96 Autonomous Phase Portrait](paper/figures/fig2_phase_portrait_attractor.png)
![Figure 3: Multi-Horizon Error Scaling & Spectral Ablation](paper/figures/fig3_error_scaling_ablation.png)
![Figure 4: Two-Level Scan Runtime Scaling](paper/figures/fig4_hardware_scaling.png)

---

## Reproducibility & Usage

```bash
pip install -r requirements.txt
pip install -e .

# Quick standalone smoke test (includes full (q, p, s) contact scan)
python standalone_contact_ssm.py --embedding linear

# Numerical geometric & conformal contactomorphism tests (float64)
python experiments/verify_symplectic_invariance.py

# Runtime scaling (L=64..4096) & 3-seed benchmarks
python experiments/benchmark_scaling.py
python experiments/train_chaotic_forecasting.py
python experiments/benchmark_multihorizon.py
python experiments/benchmark_general.py
python experiments/ablation_fourier_vs_wavelet.py

# Regenerate all figures from experiments/results/
python scripts/generate_paper_figures.py
```

---

## Citation & License

```bibtex
@article{gangwar2026contactssm,
  title={Conformal Contact State-Space Models via Strang Contact-Cayley Splitting for Long-Horizon Dynamical Sequence Modeling},
  author={Gangwar, Kartikeya},
  year={2026},
  doi={10.5281/zenodo.24377514},
  publisher={Zenodo}
}
```

Licensed under the [MIT License](LICENSE).
