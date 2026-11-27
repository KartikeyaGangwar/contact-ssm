# Contact-SSM: Conformal Contact State-Space Models via Strang Contact-Cayley Splitting

**Architect:** Kartikeya Gangwar (Lead Investigator / Mathematical Formulation)  
**Target Venues:** *Journal of Statistical Mechanics: Theory and Experiment (JSTAT, IOP + SISSA)* & *ICLR 2027 Workshop Track*

---

## 1. Overview & Mathematical Formulation

**Contact-SSM** evolves sequence representations on an odd-dimensional contact Hamiltonian manifold $\mathcal{M} = \mathbb{R}^{2d+1}$ with canonical Darboux coordinates $\mathbf{z} = (\mathbf{q}, \mathbf{p}, s) \in \mathbb{R}^{2d+1}$, contact 1-form $\alpha = ds - \mathbf{p}^T d\mathbf{q}$, and Reeb vector field $R = \partial/\partial s$.

Parameterizing a quadratic-affine contact Hamiltonian $\mathcal{H}(\mathbf{q}, \mathbf{p}, s) = \frac{1}{2}\mathbf{p}^T\mathbf{M}^{-1}\mathbf{p} + \frac{1}{2}\mathbf{q}^T\mathbf{K}\mathbf{q} + \gamma s$ yields:
$$\dot{\mathbf{q}} = \mathbf{M}^{-1}\mathbf{p}, \qquad \dot{\mathbf{p}} = -\mathbf{K}\mathbf{q} - \gamma \mathbf{p}, \qquad \dot{s} = \frac{1}{2}\mathbf{p}^T\mathbf{M}^{-1}\mathbf{p} - \frac{1}{2}\mathbf{q}^T\mathbf{K}\mathbf{q} - \gamma s.$$

## 2. Exact Strang Contact-Cayley Splitting

Direct unsplit midpoint discretization introduces an $\mathcal{O}(\gamma \Delta t^3)$ defect ($8.40 \times 10^{-6}$) in the contact 1-form pullback. Symmetric **Strang Contact-Cayley Splitting**,
$$\mathbf{\Psi}_{\mathrm{Strang}}(\Delta t) = \mathbf{D}(\Delta t / 2) \circ \mathbf{\Psi}_0(\Delta t) \circ \mathbf{D}(\Delta t / 2),$$
composes exact Reeb conformal scaling $\mathbf{D}(\tau): (\mathbf{q}, \mathbf{p}, s) \mapsto (\mathbf{q}, e^{-\gamma\tau}\mathbf{p}, e^{-\gamma\tau}s)$ with the conservative symplectic Cayley/midpoint map $\mathbf{\Psi}_0(\Delta t)$ ($\gamma = 0$):
1. **Exact Conformal Contactomorphism:** $\mathbf{\Psi}_{\mathrm{Strang}}(\Delta t)^* \alpha = e^{-\gamma\Delta t}\alpha$ to IEEE-754 `float64` machine precision ($2.22 \times 10^{-16}$ for $\gamma=0.5$, $6.66 \times 10^{-16}$ for $\gamma=0$).
2. **Symplectic 2-Form & Energy Conservation ($\gamma = 0$):** $|\det(\mathbf{\Phi}_0) - 1| = 4.44 \times 10^{-16}$, $|\lambda_i| = 1$, and $10^4$-step harmonic energy drift $\le 4.50 \times 10^{-13}$.
3. **Lyapunov Contractivity ($\gamma > 0$):** $\det(\mathbf{\Phi}_{\mathrm{Strang}}) = e^{-d\gamma\Delta t} < 1$, $\rho(\mathbf{\Phi}_{\mathrm{Strang}}) < 1$, and $E_{t+1} \le E_t$.

## 3. Two-Level Block-Parallel Associative Scan

State updates evaluate in two cascaded $\mathcal{O}(\log L)$ associative prefix scans:
1. $2 \times 2$ affine scan on $(\mathbf{q}_t, \mathbf{p}_t)$ using our closed-form Strang Contact-Cayley matrix.
2. $1\mathrm{D}$ scalar affine scan on $s_t$ driven by the midpoint mechanical Lagrangian $\mathcal{L}_{\mathrm{mech}}(\bar{\mathbf{q}}_t, \bar{\mathbf{p}}_t)$.

Using a two-level intra/inter-chunk block reduction (`chunk_size=16`) matches sequential evaluation to $7.99 \times 10^{-15}$ (`2x2`) and $4.00 \times 10^{-15}$ (`1D`) while achieving a **$34.51\times$ wall-clock speedup** at $L=4096$ ($442.75\,\mathrm{ms}$ vs.\ $15{,}279.49\,\mathrm{ms}$).
