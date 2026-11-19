# Contact-SSM: Geometric Contact State-Space Models for Long-Horizon Dynamical Sequence Modeling

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24377514.svg)](https://doi.org/10.5281/zenodo.24377514)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA Acceleration](https://img.shields.io/badge/CUDA-11.8+-76b900.svg?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Preprint: Zenodo](https://img.shields.io/badge/Preprint-Zenodo-024dad.svg)](https://zenodo.org/records/24377514)

> **Implementation of "Contact-SSM: Geometric Contact State-Space Models for Long-Horizon Dynamical Sequence Modeling"**  
> **Author:** Kartikeya Gangwar (Department of Mathematics, University of Delhi)  
> **Contact:** `kartikeysingh525@protonmail.com` | [GitHub](https://github.com/KartikeyaGangwar) | [ORCID: 0009-0009-1973-7532](https://orcid.org/0009-0009-1973-7532) | [Zenodo DOI: 10.5281/zenodo.24377514](https://doi.org/10.5281/zenodo.24377514)

---

## Overview and Formulation

Modeling dynamical sequences over long horizons presents structural trade-offs across existing model families:
* **Transformers (PatchTST, iTransformer):** Incur $\mathcal{O}(L^2)$ context complexity and can suffer from cumulative phase error across autoregressive rollouts due to a lack of continuous dynamical constraints.
* **Standard State-Space Models (S4, Mamba):** Enable $\mathcal{O}(L)$ training via associative prefix scans, but typically restrict latent state transitions to contractive dissipative decay ($\mathrm{Re}(\lambda) < 0$). This parameterization damps harmonic modes and can degrade forecasting accuracy over long horizons.

**Contact-SSM** addresses this trade-off by formulating sequence transitions within the framework of **Contact Hamiltonian Geometry**:
1. **Contact State Space $\mathbf{z} = (\mathbf{q}, \mathbf{p}, s) \in \mathbb{R}^{2d+1}$**: Incorporates coordinate positions $\mathbf{q}$, conjugate momenta $\mathbf{p}$, and a contact action coordinate $s$ that models dissipation and non-conservative driving forces.
2. **Lie-Algebraic Parameterization on $\mathfrak{sp}(2d, \mathbb{R}) \oplus \mathbb{R}$**: Separates conservative Hamiltonian rotation from adaptive dissipation.
3. **Generalized Symplectic Cayley Transform**: Enforces spectral stability on the complex unit disk ($|\lambda| \le 1$), preserving symplectic structure with an empirical precision of $4.44 \times 10^{-16}$ in conservative modes.
4. **Parallel Associative Prefix Scan**: Satisfies associative monoid properties, admitting parallel prefix scans in $\mathcal{O}(\log L)$ depth on GPU architectures.

**Implementation scope:** the released block currently propagates the damped $(q,p)$ phase
coordinates only. The scalar contact action coordinate $s$ from the full mathematical
formulation is not yet part of the neural state, so claims below should be read as a
phase-space damped SSM implementation rather than a complete $(q,p,s)$ contact flow.

---

## Empirical Results

### 1. ETTh2 Benchmark ($L=96, H=96$)

Evaluation on the ETTh2 benchmark comparing Contact-SSM with linear and dissipative state-space baselines:

| Model Architecture | Test MSE ↓ | Test MAE ↓ | Parameters | Relative Performance vs. SSM |
| :--- | :---: | :---: | :---: | :---: |
| Standard SSM (Mamba-style decay) | 1.7068 | 1.0711 | 43,815 | Degraded rollout |
| DLinear | 0.3354 | 0.3906 | 18,624 | $-80.3\%$ |
| Contact-SSM + Wavelet (Ours) | 0.3135 | 0.3576 | 71,071 | $-81.6\%$ |
| **Contact-SSM + Linear (Ours)** | **0.3080** | **0.3536** | 68,783 | **$-81.9\%$ (Lowest Error)** |

*Contact-SSM yields an $8.2\%$ MSE reduction relative to DLinear and an $81.9\%$ reduction relative to the standard SSM on ETTh2.*

---

### 2. ETTh1 Multi-Horizon Benchmark ($L=96$)

Multi-horizon evaluation on ETTh1 across horizons $H \in \{96, 192, 336\}$:

| Horizon $H$ | Metric | DLinear | Standard SSM | Contact-SSM (Ours) | Relative Reduction vs. SSM |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **96** | MSE / MAE | 0.3864 / 0.3986 | 0.4733 / 0.4830 | **0.3846 / 0.4060** | $-18.7\%$ |
| **192** | MSE / MAE | **0.4360** / **0.4293** | 0.5695 / 0.5391 | 0.4596 / 0.4488 | $-19.3\%$ |
| **336** | MSE / MAE | **0.4825** / **0.4597** | 0.6973 / 0.6228 | 0.4839 / 0.4630 | $-30.6\%$ |

---

## Visualizations

### Long-Horizon Autoregressive Rollout ($H=336$ Steps / 14 Days) on ETTh1
![Figure 1: Multi-Horizon Rollout](paper/figures/fig1_multihorizon_rollout.png)

### Phase-Space Dynamics on Chaotic Lorenz-96 System
![Figure 2: Phase Portrait](paper/figures/fig2_phase_portrait_attractor.png)

### Error Scaling across Horizons and Spectral Ablation Convergence
![Figure 3: Ablation Scaling](paper/figures/fig3_error_scaling_ablation.png)

---

## Installation and Usage

### Single-file readable implementation

If you want to study the complete forward path without navigating the package
modules, open [`standalone_contact_ssm.py`](standalone_contact_ssm.py). It contains
the Cayley math, associative scan, RevIN, Fourier/wavelet embeddings, contact
blocks, forecaster, window utility, W1 metric, and a runnable smoke test:

```bash
python standalone_contact_ssm.py --embedding linear
```

```bash
git clone https://github.com/KartikeyaGangwar/contact-ssm.git
cd contact-ssm
pip install -e .
```

### Basic Model Instantiation

```python
import torch
from contact_ssm.models.forecaster import ContactSSMForecaster

# Initialize Contact-SSM Forecaster
model = ContactSSMForecaster(
    c_in=7,                  # Number of multivariate channels
    seq_len=96,              # Lookback window L
    pred_len=96,             # Forecast horizon H
    d_model=64,              # Latent model dimension
    d_state=32,              # Contact Hamiltonian modes
    n_layers=2,              # Number of stacked Contact-SSM blocks
    embedding_type="linear", # 'linear', 'wavelet', or 'fourier'
    use_revin=True,          # Reversible Instance Normalization
    channel_independence=True# Channel-independent processing
).cuda()

# Forward pass on GPU (Parallel Associative Prefix Scan)
x = torch.randn(32, 96, 7).cuda()  # (Batch, Lookback, Variates)
y_pred = model(x)                  # (Batch, Forecast, Variates)
print("Forecast Shape:", y_pred.shape)  # torch.Size([32, 96, 7])
```

---

## Repository Structure

```
contact-ssm/
├── contact_ssm/
│   ├── ops/
│   │   ├── cayley.py               # Analytical O(d) Symplectic Cayley Transform
│   │   ├── scan.py                 # GPU Parallel Associative Prefix Scan
│   │   └── metrics.py              # 1-Wasserstein & Sliced Optimal Transport Metrics
│   ├── layers/
│   │   ├── contact_cell.py         # Selective Contact-SSM Block
│   │   ├── revin.py                # Reversible Instance Normalization (ICLR 2022)
│   │   ├── wavelet_embedding.py    # Mexican Hat Wavelet (Poisson -∇²G Kernel)
│   │   └── fourier_embedding.py    # Multi-Scale Fourier Feature Embedding
│   └── models/
│       ├── forecaster.py           # Unified End-to-End ContactSSMForecaster
│       └── baselines.py            # DLinear and Standard Dissipative SSM Baselines
├── data/
│   ├── benchmark_loader.py         # Standardized DataLoaders (ETTh1, ETTh2, etc.)
│   └── synthetic_chaotic.py        # Lorenz-96 Chaotic Attractor Generator
├── experiments/
│   ├── verify_symplectic_invariance.py # Numerical verification of |det(Phi)| == 1.0
│   ├── benchmark_etth1.py          # ETTh1 Head-to-Head Benchmark
│   ├── benchmark_general.py        # ETTh2 / ETTm1 Benchmark Runner
│   ├── benchmark_multihorizon.py   # Multi-Horizon Benchmark (H in {96, 192, 336})
│   └── ablation_fourier_vs_wavelet.py  # Spectral Embedding Ablation Study
├── paper/
│   ├── main.tex                    # Complete Publication LaTeX Manuscript
│   ├── references.bib              # BibTeX Bibliography
│   ├── main.pdf                    # Compiled 8-Page Publication Manuscript
│   └── figures/                    # Publication Vector & High-Res PNG Figures
├── scripts/
│   └── generate_paper_figures.py   # Exact LaTeX-Styled Figure Generator
├── setup.py                        # Python Package Setup
├── pyproject.toml                  # Modern Build Specification
└── README.md                       # Documentation & Empirical Benchmarks
```

---

## Citation

If you build upon this architecture or use Contact-SSM in your research, please cite:

```bibtex
@article{gangwar2026contactssm,
  title={Contact-SSM: Geometric Contact State-Space Models for Long-Horizon Dynamical Sequence Modeling},
  author={Gangwar, Kartikeya},
  year={2026},
  doi={10.5281/zenodo.24377514},
  publisher={Zenodo}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
