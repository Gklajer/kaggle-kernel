# Detailed Findings

Extended analysis, sweep tables, and negative results from the experimentation process.

## Cache Bug (Phase 1)

`_hog_ckn_cache` keyed on `id(X2)` only but cached features with `w_hog` baked in.
When sweeping `w_hog`, all experiments after the first reused stale features.
Fix: cache raw (H2_n, C2) separately, apply `w_hog` at call time. Architecture
params now included in all cache keys.

## HOG+CKN3 Weight Sweep (post cache-fix)

| w_hog | d   | Val Acc |
| :---- | :-- | :------ |
| 0.02  | 4   | 0.6560  |
| 0.08  | 3   | 0.6560  |
| 0.05  | 3   | 0.6540  |
| 0.10  | 3   | 0.6510  |

lambda_reg=1e-5 confirmed optimal (swept 1e-6 to 1e-3).
sigma=0.6 confirmed near-optimal (partial sweep).

## Scattering Standalone and Two-Way Combos

| Method                           | Val Acc | Notes                 |
| :------------------------------- | :------ | :-------------------- |
| Scattering standalone (d=3, J=2) | 0.556   | Pure wavelet features |
| Scattering+CKN2 concat           | 0.625   | Complements CKN       |
| HOG+Scat+CKN2 (w=0.05/0.10)      | 0.670   | Best triple           |
| HOG+Scat+CKN2 (w=0.05/0.15)      | 0.669   |                       |
| HOG+Scat+CKN2 (w=0.08/0.15/d=2)  | 0.666   |                       |

## Phase 0 — Fisher Vector / RFF Branch

| Method                            | Val Acc | Notes                  |
| :-------------------------------- | :------ | :--------------------- |
| Fisher Vector Linear Ridge (K=32) | 0.499   | Not competitive        |
| FV+HOG Poly d=3                   | 0.639   | Viable but below CKN   |
| RFF Color HOG (σ=12, 4096 feat)   | 0.515   | Approximation too weak |
| RFF Multi-Scale (σ=2/5/10, 1024)  | 0.337   | Under-approximation    |
| RFF Raw Pixel                     | 0.159   | Raw pixels useless     |

## Quad J=3 Full Weight Sweep (w_hog=0.05 fixed)

| w_scat | w_cov | Val Acc    |
| :----- | :---- | :--------- |
| 0.08   | 0.05  | **0.7010** |
| 0.08   | 0.08  | 0.7000     |
| 0.08   | 0.10  | 0.6990     |
| 0.08   | 0.03  | 0.6900     |
| 0.10   | 0.10  | 0.6990     |
| 0.10   | 0.08  | 0.6960     |
| 0.10   | 0.05  | 0.6950     |
| 0.10   | 0.03  | 0.6820     |
| 0.12   | 0.10  | 0.6940     |
| 0.12   | 0.08  | 0.6930     |
| 0.12   | 0.05  | 0.6840     |
| 0.12   | 0.03  | 0.6840     |
| 0.15   | 0.10  | 0.6900     |
| 0.15   | 0.08  | 0.6900     |
| 0.15   | 0.05  | 0.6790     |
| 0.15   | 0.03  | 0.6830     |

## Negative Results

| Experiment                  | Val Acc | Finding                                         |
| :-------------------------- | :------ | :---------------------------------------------- |
| order=2 scattering (J=3)    | 0.678   | Too many dims for 8000 samples, overfits        |
| CKN L2=768 (quad J=3)       | 0.695   | No gain from larger layer-2                     |
| CKN 512/768                 | OOM     | Layer-1 ≥384 exceeds memory                     |
| CKN 384/512                 | OOM     | Same                                            |
| MKL (pre gradient-norm fix) | 0.142   | Gradient collapse, 100% on weakest kernel       |
| MKL (post fix)              | —       | 50×8000² solves too slow, skipped               |
| Cosine kernel normalization | 0.562   | No gain on polynomial (already scale-invariant) |
| Chi-squared on HOG          | 0.466   | Underperforms polynomial                        |
| SVM (C=1, C=10)             | 0.552   | Not converged, ridge wins                       |
| Color HOG 3-scale           | 0.445   | cell=2 too noisy at 32×32                       |

## Phase 2 — Fusion / Scalable Lane Follow-Up

| Method                           | Val Acc | Notes                                                                            |
| :------------------------------- | :------ | :------------------------------------------------------------------------------- |
| Late fusion HOG+Scat+Cov+CKN     | 0.698   | True kernel-level fusion is close, but still 0.3pp below the early-concat winner |
| Late fusion HOG+Scat+Cov+CKN OVO | —       | Dense OVO fit did not complete after 40+ minutes on the standard split           |
| RFF HOG+Scat+Cov                 | 0.365   | Explicit random features fail to preserve the dense-kernel gains                 |
| RFF HOG+Scat+Cov+CKN             | 0.319   | Injecting CKN features into the RFF lane degrades further                        |
| RFF raw pixels + ZCA             | 0.095   | Whitening does not rescue raw pixels; keep this branch isolated                  |

Takeaways:

- The current quad concat polynomial kernel remains the strongest validated configuration.
- Late fusion is a credible alternative but not a gain at the current weighting and normalization scheme.
- The approximate primal lane is not yet competitive; the bottleneck is representational collapse, not regularization tuning.
- One-vs-one with dense late-fusion kernels is currently dominated by compute cost and should not be part of the main iteration loop.
