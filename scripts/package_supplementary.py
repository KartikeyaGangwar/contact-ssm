"""Creates a clean, double-anonymous supplementary code archive for Nonlinearity (IOP/LMS) & ICLR 2027 Workshop."""

import os
import zipfile

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_ZIP = os.path.join(ROOT_DIR, "paper", "supplementary_code.zip")

INCLUDE_DIRS = [
    "contact_ssm",
    "experiments",
    "data",
    "scripts",
]

INCLUDE_FILES = [
    "requirements.txt",
    "standalone_contact_ssm.py",
]

ANONYMOUS_README = """# Contact-SSM: Supplementary Reproducibility Package (Double-Anonymous)

This archive provides the full double-anonymous PyTorch implementation of **Contact-SSM** with the Strang Contact-Cayley splitting integrator on R^(2d+1), exact conformal contactomorphism verification, parallel associative prefix scans (2x2 phase + 1D action), genuine baselines, and reproducible benchmark scripts.

## Setup
```bash
pip install -r requirements.txt
pip install -e .
```

## Verification & Reproducibility
```bash
python experiments/verify_symplectic_invariance.py
python experiments/benchmark_scaling.py
python experiments/train_chaotic_forecasting.py
python experiments/benchmark_multihorizon.py
python experiments/benchmark_general.py
python experiments/ablation_fourier_vs_wavelet.py
python scripts/generate_paper_figures.py
```
"""

ANONYMOUS_SETUP = """from setuptools import setup, find_packages

setup(
    name="contact-ssm",
    version="0.2.0",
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
    print(f"Creating double-anonymous supplementary zip at: {OUTPUT_ZIP}")
    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for d in INCLUDE_DIRS:
            dir_path = os.path.join(ROOT_DIR, d)
            for root, _, files in os.walk(dir_path):
                if "__pycache__" in root or ".git" in root or "results" in root:
                    continue
                for f in files:
                    if f.endswith((".pyc", ".pyo", ".DS_Store")):
                        continue
                    full_p = os.path.join(root, f)
                    rel_p = os.path.relpath(full_p, ROOT_DIR)
                    zf.write(full_p, rel_p)

        for f in INCLUDE_FILES:
            full_p = os.path.join(ROOT_DIR, f)
            if os.path.exists(full_p):
                zf.write(full_p, f)

        zf.writestr("README.md", ANONYMOUS_README)
        zf.writestr("setup.py", ANONYMOUS_SETUP)

    size_kb = os.path.getsize(OUTPUT_ZIP) / 1024
    print(f"Successfully created {OUTPUT_ZIP} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    build_zip()
