# Experiments Log

This file tracks the different kernel methods, hyperparameters, and their results.

| Date       | Method / Kernel              | Hyperparameters                                  | Val Accuracy | Kaggle Accuracy | Notes                                                                                        |
| :--------- | :--------------------------- | :----------------------------------------------- | :----------- | :-------------- | :------------------------------------------------------------------------------------------- |
| 2026-03-08 | Kernel Ridge (Linear)        | lambda=0.1, scaled(0-1)                          | 0.1580       | -               | Baseline. Fails to separate complex 3072D image features directly.                           |
| 2026-03-08 | Kernel Ridge (RBF)           | lambda=0.1, sigma=5.0                            | 0.0840       | -               | Worse than random. Sigma is highly uncalibrated for high dimensional distance (~512).        |
| 2026-03-08 | Patch Polynomial             | lambda=0.01, d=2, p=8x8, s=8                     | 0.2890       | -               | Great improvement. Convolutional patch invariants prove effective                            |
| 2026-03-08 | Patch Matching RBF           | lambda=0.1, sigma=5.0, p=8x8                     | 0.0840       | -               | Equivalent to standard RBF under extreme dimensional spacing                                 |
| 2026-03-09 | HOG Poly (gray)              | lambda=1e-5, d=5, cell=4, bins=9, block=2        | 0.5390       | -               | HOG features on grayscale. Massive jump from raw-pixel kernels.                              |
| 2026-03-09 | Color HOG Poly               | lambda=1e-5, d=5, cell=4, bins=9, block=2        | 0.5640       | -               | Per-channel HOG on RGB + poly kernel. +27.5pp over patch poly.                               |
| 2026-03-09 | Color HOG Poly (normalized)  | lambda=1e-5, d=5, cell=4, normalize=True         | 0.5620       | -               | Cosine kernel normalization. Slight regression (-0.2pp). Polynomial already scale-invariant. |
| 2026-03-09 | Color HOG Chi-Squared        | lambda=1e-5, gamma=1.0, cell=4, bins=9           | 0.4660       | -               | Chi-squared kernel on color HOG. Underperforms polynomial; gamma likely needs tuning.        |
| 2026-03-09 | Color HOG Intersection       | lambda=1e-5, cell=4, bins=9                      | 0.3840       | -               | Histogram intersection kernel. Non-parametric, underfits on 4000 samples.                    |
| 2026-03-09 | Chi2 + Poly Combined         | lambda=1e-5, 0.7*poly + 0.3*chi2, cell=4, bins=9 | 0.5640       | -               | Mixing chi2 preserves poly baseline; chi2 component does not add signal.                     |
| 2026-03-09 | Color HOG 3-Scale Poly       | lambda=1e-5, d=5, cell=2+4+8, w=0.5/0.3/0.2      | 0.4450       | -               | cell=2 produces 24300-dim descriptors on 32×32; representation too noisy.                    |
| 2026-03-09 | Color HOG 2-Scale + Augment  | lambda=1e-5, d=5, cell=4+8, w=0.5/0.5, flips     | 0.5890       | -               | Augmentation drives gain; 2-scale adds no extra lift over single scale + augment.            |
| 2026-03-09 | Color HOG SVM (C=1)          | C=1, d=5, cell=4, bins=9, 2000 iter              | 0.5520       | -               | Fixed dual gradient bug. Ridge still wins; SVM coordinate descent not fully converged.       |
| 2026-03-09 | Color HOG SVM (C=10)         | C=10, d=5, cell=4, bins=9, 1000 iter             | 0.5520       | -               | C has no effect at this convergence level; more iterations needed.                           |
| 2026-03-09 | **Color HOG Poly + Augment** | lambda=1e-5, d=5, cell=4, bins=9, flips          | **0.5890**   | -               | **New best.** +2.5pp over baseline. Horizontal flip augmentation doubles effective N.        |

## Latest CKN Results

- 2026-03-09, CKN Poly: `lambda=1e-5`, `d=3`, `sigma=0.6`, 2-layer Nystrom CKN, validation accuracy `0.5400`. Standalone CKN underperformed the best Color HOG setup despite the richer local invariances.
- 2026-03-09, HOG + CKN Gram Combo: `lambda=1e-7`, `d=3`, `w_hog=0.2`, `w_ckn=0.8`, cosine-normalized Gram combination, validation accuracy `0.6300`. Normalization was required because the HOG polynomial Gram dominated the raw CKN scale.
- 2026-03-09, HOG + CKN Feature Concat: `lambda=1e-5`, `d=5`, `w_hog=0.3`, `sigma=0.6`, `cell=4`, `bins=9`, validation accuracy `0.6320-0.6350`, Kaggle accuracy `0.6150`. This is the current best setup.

Current public leaderboard snapshot on 2026-03-09: rank 10, score 0.6150. Top public score: 0.6850.
