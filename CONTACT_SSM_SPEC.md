# Contact-SSM: Geometric Contact State-Space Models for Long-Horizon Dynamical Time Series Forecasting

**Architects:** Kartikeya Gangwar (Lead Investigator / Mathematical Formulation)  
**Status:** Architectural Blueprint & Mathematical Specification (v1.0)  
**Target:** Top-Tier ML / Mathematical Data Science (NeurIPS / ICML / SIMODS)

---

## 1. Overview and Problem Formulation

Long-horizon sequence modeling in dynamical systems presents distinct architectural trade-offs across existing paradigms:

1. **Transformers (PatchTST, iTransformer):**
   * *Characteristics:* Self-attention scales quadratically $\mathcal{O}(L^2)$ and is permutation-symmetric. In multi-step autoregressive rollouts, errors accumulate over extended horizons without continuous dynamical invariants.
2. **Standard State-Space Models (S4, Mamba):**
   * *Characteristics:* Standard recurrence formulations $\dot{h}(t) = \mathbf{A}h(t) + \mathbf{B}x(t)$ constrain $\mathbf{A}$ to negative real diagonal matrices (decaying HiPPO) to ensure stability. This induces an inherently contractive/dissipative flow that suppresses harmonic oscillatory modes over long horizons.
3. **Neural ODEs & Hamiltonian Neural Networks (HNNs):**
   * *Characteristics:* While symplectic integrators preserve geometric structures, standard numerical integration relies on sequential time stepping ($\mathcal{O}(L)$ sequential operations with high number of function evaluations), limiting training throughput on long sequences.

### The Contact-SSM Formulation
**Contact-SSM** formulates continuous sequence transitions on **Contact Hamiltonian Manifolds** while preserving compatibility with **Parallel Associative Prefix Scans** ($\mathcal{O}(L)$ work complexity, $\mathcal{O}(\log L)$ parallel depth on GPUs).

```
   ┌────────────────────────────────────────────────────────┐
   │             Extended Phase Space (2d + 1)              │
   │   q (Coordinate/State)  |  p (Momenta)  |  s (Action)  │
   └───────────────────────────┬────────────────────────────┘
                               │
               Infinitesimal Generator K ∈ sp(2d) ⊕ R
                               │
            Generalized Symplectic Cayley Transform
                 (Unit Disk Spectral Stability)
                               │
             Associative Scan Operator (A ∘ B)
          ┌────────────────────┴───────────────────┐
          │                                        │
    Training Phase                           Inference Phase
  O(L) Parallel Scan                      O(1) Recurrent Step
  Full GPU Tensor Core                  Zero-Latency Streaming
```

---

## 2. Mathematical Formulation: Contact Phase Space

### 2.1 The Contact Manifold
Let the latent state of our dynamical model live on an odd-dimensional smooth manifold $\mathcal{M} = \mathbb{R}^{2d + 1}$, with coordinates:
$$\mathbf{z} = \begin{bmatrix} \mathbf{q} \\ \mathbf{p} \\ s \end{bmatrix} \in \mathbb{R}^{2d + 1}$$
* $\mathbf{q} \in \mathbb{R}^d$: Generalized latent coordinates (representing the observed state / signal).
* $\mathbf{p} \in \mathbb{R}^d$: Conjugate latent momenta (representing rate of change / latent inertia).
* $s \in \mathbb{R}$: Contact action coordinate (representing internal dissipation, entropy, and energy exchange with external driving inputs).

The manifold is equipped with the standard **contact 1-form**:
$$\alpha = ds - \mathbf{p}^T d\mathbf{q} = ds - \sum_{i=1}^d p_i dq^i$$
The contact condition is satisfied globally: $\alpha \wedge (d\alpha)^d \neq 0$, defining a completely non-integrable hyper-plane distribution $\xi = \ker \alpha$.

### 2.2 Contact Hamiltonian Dynamics
Given a contact Hamiltonian function $\mathcal{H}(\mathbf{q}, \mathbf{p}, s): \mathbb{R}^{2d+1} \to \mathbb{R}$, the unique contact vector field $X_{\mathcal{H}}$ satisfying:
$$\iota_{X_{\mathcal{H}}} \alpha = -\mathcal{H}, \quad \iota_{X_{\mathcal{H}}} d\alpha = d\mathcal{H} - (R \mathcal{H})\alpha$$
(where $R = \frac{\partial}{\partial s}$ is the Reeb vector field) yields the continuous-time evolution equations:

$$\boxed{
\begin{aligned}
\dot{\mathbf{q}} &= \nabla_{\mathbf{p}} \mathcal{H} \\
\dot{\mathbf{p}} &= -\nabla_{\mathbf{q}} \mathcal{H} - \mathbf{p} \frac{\partial \mathcal{H}}{\partial s} \\
\dot{s} &= \mathbf{p}^T \nabla_{\mathbf{p}} \mathcal{H} - \mathcal{H}
\end{aligned}
}$$

> **Key Theoretical Insight:**
> * When $\frac{\partial \mathcal{H}}{\partial s} = 0$, the $(\mathbf{q}, \mathbf{p})$ sub-system reduces **exactly** to the classical conservative Hamiltonian equations ($\dot{\mathbf{q}} = \nabla_{\mathbf{p}} \mathcal{H}$, $\dot{\mathbf{p}} = -\nabla_{\mathbf{q}} \mathcal{H}$), preserving the symplectic 2-form $\omega = d\mathbf{q} \wedge d\mathbf{p}$.
> * When $\frac{\partial \mathcal{H}}{\partial s} \neq 0$, the system models **viscous damping, Rayleigh dissipation, or non-conservative driving force** without breaking the underlying geometric Lie algebra!

---

## 3. Lie-Algebraic Parameterization & Linear-Contact Decomposition

> **Implementation note:** the current neural implementation uses the $(q,p)$ phase
> subsystem and its damped Cayley discretization. It does not currently propagate the
> scalar contact action coordinate $s$; therefore the code should not be interpreted as
> a full $(2d+1)$-dimensional contact integrator until that state is implemented.

To construct an associative state-space model, we parameterize the contact Hamiltonian $\mathcal{H}$ as a quadratic-affine form:
$$\mathcal{H}(\mathbf{q}, \mathbf{p}, s) = \frac{1}{2} \mathbf{p}^T \mathbf{M}^{-1} \mathbf{p} + \frac{1}{2} \mathbf{q}^T \mathbf{K} \mathbf{q} + \gamma s$$
where:
* $\mathbf{M} \in \mathbb{R}^{d \times d}$ is a positive-definite mass/inertia matrix.
* $\mathbf{K} \in \mathbb{R}^{d \times d}$ is a symmetric positive-semidefinite stiffness/potential matrix.
* $\gamma \in \mathbb{R}_{\ge 0}$ is a non-negative dissipation/damping coefficient.

Substituting this quadratic $\mathcal{H}$ into the Contact Hamiltonian field gives:
$$\dot{\mathbf{q}} = \mathbf{M}^{-1} \mathbf{p}$$
$$\dot{\mathbf{p}} = -\mathbf{K}\mathbf{q} - \gamma \mathbf{p}$$
$$\dot{s} = \mathbf{p}^T \mathbf{M}^{-1} \mathbf{p} - \left( \frac{1}{2}\mathbf{p}^T \mathbf{M}^{-1}\mathbf{p} + \frac{1}{2}\mathbf{q}^T \mathbf{K}\mathbf{q} + \gamma s \right) = \frac{1}{2}\mathbf{p}^T \mathbf{M}^{-1}\mathbf{p} - \frac{1}{2}\mathbf{q}^T \mathbf{K}\mathbf{q} - \gamma s$$

### Block Generator Matrix
For the linear phase coordinates $\mathbf{w} = \begin{bmatrix} \mathbf{q} \\ \mathbf{p} \end{bmatrix} \in \mathbb{R}^{2d}$, the system matrix is:
$$\mathcal{A}_{\text{phase}} = \begin{bmatrix} \mathbf{0} & \mathbf{M}^{-1} \\ -\mathbf{K} & -\gamma \mathbf{I} \end{bmatrix} = \underbrace{\begin{bmatrix} \mathbf{0} & \mathbf{M}^{-1} \\ -\mathbf{K} & \mathbf{0} \end{bmatrix}}_{\in \mathfrak{sp}(2d, \mathbb{R}) \text{ (Conservative)}} - \underbrace{\begin{bmatrix} \mathbf{0} & \mathbf{0} \\ \mathbf{0} & \gamma \mathbf{I} \end{bmatrix}}_{\text{Dissipation}}$$

This cleanly decomposes the operator into a **pure symplectic Lie algebra generator** plus a **strictly non-positive dissipative contractive term**.

---

## 4. Structure-Preserving Discretization: Generalized Cayley Transform

Standard Runge-Kutta / Euler discretization destroys the symplectic structure and leads to numerical energy drift over long horizons. 

Instead, we employ the **Generalized Symplectic Cayley Transform**:
$$\mathbf{\Phi}(\Delta t) = \left( \mathbf{I} - \frac{\Delta t}{2} \mathcal{A}_{\text{phase}} \right)^{-1} \left( \mathbf{I} + \frac{\Delta t}{2} \mathcal{A}_{\text{phase}} \right)$$

### Theorem 1 (Spectral Stability & Invariance):
1. **Conservative Case ($\gamma = 0$):**
   The continuous matrix $\mathcal{A}_{\text{phase}}$ is Hamiltonian. Its Cayley transform $\mathbf{\Phi}(\Delta t)$ is **strictly symplectic**:
   $$\mathbf{\Phi}^T \mathbf{J} \mathbf{\Phi} = \mathbf{J}, \quad \text{where } \mathbf{J} = \begin{bmatrix} \mathbf{0} & \mathbf{I}_d \\ -\mathbf{I}_d & \mathbf{0} \end{bmatrix}$$
   All eigenvalues lie exactly on the complex unit circle: $|\lambda_i| = 1, \ \forall i$. **Energy is conserved to machine precision over infinite horizons without damping.**
2. **Dissipative Case ($\gamma > 0$):**
   All eigenvalues of $\mathcal{A}_{\text{phase}}$ have strictly negative real parts: $\text{Re}(\lambda) \le 0$. The Cayley transform maps the open left half-plane strictly into the open unit disk:
   $$\rho(\mathbf{\Phi}(\Delta t)) < 1$$
   **Guaranteed Lyapunov asymptotic stability; no exploding gradients.**

---

## 5. Parallel Associative Prefix Scan ($\mathcal{O}(L)$ GPU Acceleration)

The discrete-time Contact-SSM layer driven by external sequence inputs $\mathbf{x}_t \in \mathbb{R}^{d_{\text{in}}}$ is formulated as:
$$\mathbf{w}_{t+1} = \mathbf{\Phi}_t \mathbf{w}_t + \mathbf{B}_t \mathbf{x}_t$$
$$\mathbf{y}_t = \mathbf{C}_t \mathbf{w}_t + \mathbf{D}_t \mathbf{x}_t$$

where $\mathbf{\Phi}_t = \text{Cayley}(\Delta t_t, \mathbf{M}_t, \mathbf{K}_t, \gamma_t)$ is the input-dependent transition operator.

### 5.1 Associative Monoid Structure
Define the binary operator $\circ$ on the pair $(\mathbf{\Phi}, \mathbf{u})$ where $\mathbf{u}_t = \mathbf{B}_t \mathbf{x}_t$:
$$(\mathbf{\Phi}_j, \mathbf{u}_j) \circ (\mathbf{\Phi}_i, \mathbf{u}_i) = \left( \mathbf{\Phi}_j \mathbf{\Phi}_i, \ \mathbf{\Phi}_j \mathbf{u}_i + \mathbf{u}_j \right)$$

### Proof of Associativity:
For three consecutive time steps $k, j, i$:
$$\begin{aligned}
\left( (\mathbf{\Phi}_k, \mathbf{u}_k) \circ (\mathbf{\Phi}_j, \mathbf{u}_j) \right) \circ (\mathbf{\Phi}_i, \mathbf{u}_i) 
&= (\mathbf{\Phi}_k \mathbf{\Phi}_j, \mathbf{\Phi}_k \mathbf{u}_j + \mathbf{u}_k) \circ (\mathbf{\Phi}_i, \mathbf{u}_i) \\
&= \left( \mathbf{\Phi}_k \mathbf{\Phi}_j \mathbf{\Phi}_i, \ (\mathbf{\Phi}_k \mathbf{\Phi}_j)\mathbf{u}_i + (\mathbf{\Phi}_k \mathbf{u}_j + \mathbf{u}_k) \right) \\
&= (\mathbf{\Phi}_k, \mathbf{u}_k) \circ \left( (\mathbf{\Phi}_j \mathbf{\Phi}_i, \mathbf{\Phi}_j \mathbf{u}_i + \mathbf{u}_j) \right) \\
&= (\mathbf{\Phi}_k, \mathbf{u}_k) \circ \left( (\mathbf{\Phi}_j, \mathbf{u}_j) \circ (\mathbf{\Phi}_i, \mathbf{u}_i) \right) \quad \blacksquare
\end{aligned}$$

Because the operation is associative, the entire sequence length $L$ can be computed on GPU in **$\mathcal{O}(\log L)$ parallel depth and $\mathcal{O}(L)$ work complexity** using a parallel prefix scan (Blelloch scan), identical to Mamba's hardware acceleration!

---

## 6. Input-Dependent Selective Modulation (Mamba-Style Adaptation)

To give the network expressive representation power across changing regimes:
$$\Delta t_t = \tau_{\min} + (\tau_{\max} - \tau_{\min}) \cdot \sigma\left( \mathbf{W}_{\Delta} \mathbf{x}_t \right)$$
$$\gamma_t = \gamma_{\max} \cdot \sigma\left( \mathbf{W}_{\gamma} \mathbf{x}_t \right)$$
$$\mathbf{K}_t = \text{diag}\left( \exp(\mathbf{W}_K \mathbf{x}_t) \right)$$
$$\mathbf{M}_t = \text{diag}\left( \exp(\mathbf{W}_M \mathbf{x}_t) \right)$$

### Physical Interpretation:
* **Periodic / Harmonic Dynamics:** The network dynamically drives $\gamma_t \to 0$, realizing an undamped Hamiltonian system that retains phase and frequency without artificial dissipation.
* **Transient / Shock Events:** When non-stationary shocks occur, the network modulates $\gamma_t > 0$ to account for dissipation and damping.

---

## 7. Concrete File & Project Architecture

```
time series forecasting/
├── CONTACT_SSM_SPEC.md                 # Foundational architectural specification
├── requirements.txt                    # Minimal dependencies (PyTorch >= 2.4, etc.)
├── contact_ssm/
│   ├── __init__.py
│   ├── ops/
│   │   ├── __init__.py
│   │   ├── cayley.py                   # Vectorized Symplectic Cayley Transform in O(d)
│   │   └── scan.py                     # Fast parallel associative scan (torch.func.vmap)
│   ├── layers/
│   │   ├── __init__.py
│   │   ├── contact_cell.py             # Single contact SSM block
│   │   └── contact_backbone.py         # Deep multi-layer Contact-SSM encoder-forecaster
│   └── models/
│       ├── __init__.py
│       └── forecaster.py               # End-to-end forecasting pipeline
├── data/
│   ├── synthetic_chaotic.py            # Lorenz-96 & Nonlinear Pendulum generators
│   └── benchmark_loader.py             # ETT & Weather dataset loaders
└── experiments/
    ├── verify_symplectic_invariance.py # Numerical verification of |det(Phi)| == 1 & eigenvalues
    └── train_chaotic_forecasting.py    # Long-horizon chaotic benchmark
```

---

## 8. Execution Plan

1. **Phase 1: Mathematical Verification Script** (`experiments/verify_symplectic_invariance.py`)
   * Verify that for $\gamma = 0$, $\mathbf{\Phi}^T \mathbf{J} \mathbf{\Phi} = \mathbf{J}$ to float32/float64 precision.
   * Verify that eigenvalues strictly satisfy $|\lambda_i| \le 1$.
   * Benchmark wall-clock speed of $\mathcal{O}(d)$ block Cayley transform.
2. **Phase 2: Core Associative Scan Module** (`contact_ssm/ops/scan.py`)
   * Implement parallel prefix scan via PyTorch.
3. **Phase 3: Deep Contact-SSM Model** (`contact_ssm/layers/contact_cell.py`)
   * Implement selective parameters $(\Delta t_t, \gamma_t, \mathbf{K}_t, \mathbf{M}_t)$.
4. **Phase 4: Empirical Benchmarking**
   * Train on Lorenz-96 (chaotic rollout) and ETT datasets.
