from setuptools import setup, find_packages

setup(
    name="contact-ssm",
    version="0.1.0",
    description="Geometric Contact State-Space Models for Long-Horizon Dynamical Sequence Modeling",
    author="Kartikeya Gangwar",
    author_email="kartikeysingh525@protonmail.com",
    url="https://github.com/KartikeyaGangwar/contact-ssm",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.22.0",
        "scipy>=1.9.0",
        "pandas>=1.5.0",
        "matplotlib>=3.6.0",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Mathematics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
    ],
)
