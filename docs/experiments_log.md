# Experiments Log

This file tracks the different kernel methods, hyperparameters, and their results.

| Date       | Method / Kernel       | Hyperparameters                           | Val Accuracy | Kaggle Accuracy | Notes                                                                                 |
| :--------- | :-------------------- | :---------------------------------------- | :----------- | :-------------- | :------------------------------------------------------------------------------------ |
| 2026-03-08 | Kernel Ridge (Linear) | lambda=0.1, scaled(0-1)                   | 0.1580       | -               | Baseline. Fails to separate complex 3072D image features directly.                    |
| 2026-03-08 | Kernel Ridge (RBF)    | lambda=0.1, sigma=5.0                     | 0.0840       | -               | Worse than random. Sigma is highly uncalibrated for high dimensional distance (~512). |
| 2026-03-08 | Patch Polynomial      | lambda=0.01, d=2, p=8x8, s=8              | 0.2890       | -               | Great improvement. Convolutional patch invariants prove effective                     |
| 2026-03-08 | Patch Matching RBF    | lambda=0.1, sigma=5.0, p=8x8              | 0.0840       | -               | Equivalent to standard RBF under extreme dimensional spacing                          |
| 2026-03-09 | HOG Poly (gray)       | lambda=1e-5, d=5, cell=4, bins=9, block=2 | 0.5390       | -               | HOG features on grayscale. Massive jump from raw-pixel kernels.                       |
| 2026-03-09 | Color HOG Poly        | lambda=1e-5, d=5, cell=4, bins=9, block=2 | 0.5640       | -               | **New best.** Per-channel HOG on RGB + poly kernel. +27.5pp over patch poly.          |
