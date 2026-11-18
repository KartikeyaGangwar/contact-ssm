"""
Creates an anonymous supplementary code archive for double-blind submission (TMLR / ICML).
Excludes git history, cache directories, and any personal identifying metadata.
"""

import os
import zipfile
import shutil

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_ZIP = os.path.join(ROOT_DIR, "paper", "anonymous_supplementary_code.zip")

INCLUDE_DIRS = [
    "contact_ssm",
    "experiments",
    "data",
    "scripts",
]

INCLUDE_FILES = [
    "requirements.txt",
]

ANONYMOUS_README = """# Contact-SSM: Geometric Contact State-Space Models (Supplementary Code)

This package contains the complete, reproducible PyTorch implementation of **Contact-SSM** for double-blind review.

## Environment Setup

```bash
conda create -n contact_ssm python=3.10 -y
conda activate contact_ssm
pip install -r requirements.txt
pip install -e .
```

## Reproducing Empirical Results

### 1. Symplectic Invariance Verification (Theorem 1)
Verify exact determinant conservation (|det(Phi)| == 1.0 to machine precision 4.44e-16):
```bash
python experiments/verify_symplectic_invariance.py
```

### 2. Chaotic Attractor Invariance (Lorenz-96)
Train and evaluate attractor preservation with 1-Wasserstein optimal transport:
```bash
python experiments/train_chaotic_forecasting.py
```

### 3. Multi-Horizon Long-Range Rollout (ETTh1, H in {96, 192, 336})
Reproduce Table 1 multi-horizon results:
```bash
python experiments/benchmark_multihorizon.py
```

### 4. Cross-Dataset Generalization (ETTh2, H=96)
Reproduce Table 2 cross-dataset generalization benchmark:
```bash
python experiments/benchmark_general.py
```

### 5. Spectral Feature Embedding Ablation (Wavelet vs. Fourier vs. Linear)
Reproduce Table 3 ablation study:
```bash
python experiments/ablation_fourier_vs_wavelet.py
```

### 6. Publication Figure Generation
Recreate all publication figures (LaTeX Computer Modern styling):
```bash
python scripts/generate_paper_figures.py
```
"""

ANONYMOUS_SETUP = """from setuptools import setup, find_packages

setup(
    name="contact-ssm",
    version="0.1.0",
    description="Geometric Contact State-Space Models for Long-Horizon Dynamical Sequence Modeling",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.22.0",
        "scipy>=1.9.0",
        "pandas>=1.5.0",
        "matplotlib>=3.6.0",
    ],
)
"""

def build_zip():
    print(f"Creating anonymous supplementary zip at: {OUTPUT_ZIP}")
    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        # Add dirs
        for d in INCLUDE_DIRS:
            dir_path = os.path.join(ROOT_DIR, d)
            for root, _, files in os.walk(dir_path):
                if "__pycache__" in root or ".git" in root:
                    continue
                for f in files:
                    if f.endswith((".pyc", ".pyo", ".DS_Store")):
                        continue
                    full_p = os.path.join(root, f)
                    rel_p = os.path.relpath(full_p, ROOT_DIR)
                    zf.write(full_p, rel_p)

        # Add requirements
        for f in INCLUDE_FILES:
            full_p = os.path.join(ROOT_DIR, f)
            if os.path.exists(full_p):
                zf.write(full_p, f)

        # Add anonymous README and setup
        zf.writestr("README.md", ANONYMOUS_README)
        zf.writestr("setup.py", ANONYMOUS_SETUP)

    size_kb = os.path.getsize(OUTPUT_ZIP) / 1024
    print(f"Successfully created {OUTPUT_ZIP} ({size_kb:.1f} KB)")

if __name__ == "__main__":
    build_zip()
