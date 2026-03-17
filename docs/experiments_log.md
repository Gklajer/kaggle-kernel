# Experiments Log

All experiments use 80/20 split, horizontal flip augmentation (8000 train / 1000 val), ridge classifier unless noted.

| Date  | Method                           | Key Params                                   | Val Acc   | Kaggle    | Notes                                                  |
| :---- | :------------------------------- | :------------------------------------------- | :-------- | :-------- | :----------------------------------------------------- |
| 03-08 | Linear                           | λ=0.1                                        | 0.158     | —         | Baseline                                               |
| 03-08 | RBF                              | σ=5                                          | 0.084     | —         | Curse of dimensionality                                |
| 03-08 | Patch Poly                       | d=2, p=8, s=8                                | 0.289     | 0.282     | Convolutional invariants                               |
| 03-09 | HOG Poly (gray)                  | d=5, cell=4                                  | 0.539     | —         | Gradient features dominate                             |
| 03-09 | Color HOG Poly                   | d=5, cell=4                                  | 0.564     | 0.561     | Per-channel HOG                                        |
| 03-09 | Color HOG + Augment              | d=5, flips                                   | 0.589     | —         | Augmentation helps                                     |
| 03-09 | CKN 2-layer                      | d=3, σ=0.6                                   | 0.540     | —         | Learned local features                                 |
| 03-09 | HOG+CKN 2L concat                | d=5, w_hog=0.3                               | 0.632     | 0.615     | Feature-level fusion                                   |
| 03-09 | HOG+CKN 3L                       | d=3, w_hog=0.08                              | 0.656     | —         | 3-layer CKN + sweep                                    |
| 03-09 | HOG+Scat+CKN2                    | d=3, J=2, w_hog=0.05, w_scat=0.10            | 0.670     | —         | Triple concat breakthrough                             |
| 03-09 | HOG+Scat+Cov+CKN2                | d=3, J=2, w_cov=0.05                         | 0.680     | —         | Covariance adds +1pp                                   |
| 03-09 | HOG+Scat(J=3)+CKN2               | d=3, J=3                                     | 0.680     | —         | More scales helps                                      |
| 03-09 | **HOG+Scat(J=3)+Cov+CKN2**       | **d=3, w_hog=0.05, w_scat=0.08, w_cov=0.05** | **0.701** | **0.694** | **#1 on leaderboard**                                  |
| 03-09 | Quad J=3 order=2                 | order=2                                      | 0.678     | —         | Overfits (too many dims)                               |
| 03-09 | Quad J=3 CKN L2=768              | n_comp2=768                                  | 0.695     | —         | No gain from larger CKN                                |
| 03-10 | Late Fusion HOG+Scat+Cov+CKN     | d=3, J=3, weights 0.10/0.20/0.10/0.60        | 0.698     | —         | Competitive but below concat winner                    |
| 03-10 | Late Fusion HOG+Scat+Cov+CKN OVO | same kernel, OVO ridge objective             | —         | —         | Did not finish fit after 40+ min on the standard split |
| 03-10 | RFF HOG+Scat+Cov                 | σ=2/5/10, 2048 feat, J=2                     | 0.365     | —         | Scalable lane far below dense kernels                  |
| 03-10 | RFF HOG+Scat+Cov+CKN             | σ=2/5, 1024 feat, J=2                        | 0.319     | —         | Adding CKN worsened the approximate lane               |
| 03-10 | RFF Raw Pixels + ZCA             | σ=2/5/10, 2048 feat                          | 0.095     | —         | Experimental branch is non-viable                      |
| 03-17 | HOG+Scat+Cov+CKN2 + fullaugs     | flips+crops(n=2,sz=28)+jitter(b=0.15,c=0.15) | pending   | —         | Planned: `hog_scat_j3_ckn_cov_fullaugs.yaml`           |
| 03-17 | HOG+Scat+Cov+CKN2 + Mixup        | flips+mixup(n=1,α=0.2)                       | pending   | —         | Planned: `hog_scat_j3_ckn_cov_mixup.yaml`             |

Best config: `configs/experiments/hog_scat_j3_ckn_cov_concat.yaml`

New augmentation configs: `hog_scat_j3_ckn_cov_fullaugs.yaml` (flips+crops+jitter) and `hog_scat_j3_ckn_cov_mixup.yaml` (flips+Mixup).

Detailed sweep tables, cache bug analysis, and negative results: see `docs/detailed_findings.md`.
