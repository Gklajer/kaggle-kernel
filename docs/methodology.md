# Mathematical Methodology

This document maintains a high-level explanation of the mathematical paths chosen and evaluated, allowing rapid understanding without delving into the raw codebase. Theoretical backings refer to the `slides.pdf` from the ML kernel methods course.

## 1. Initial Approach: Kernel Ridge Regression (One-Vs-Rest)

To handle the 10-class image target problem, we established a **One-Vs-Rest Kernel Ridge Classifier**.

**Mathematical Strategy:**
Instead of iteratively solving massive Quadratic Programs for generic SVM formulations locally, Ridge Regression yields an explicit, closed-form exact solution.

Given $N$ samples and an induced Gram matrix $K \\in \\mathbb{R}^{N \\times N}$, the problem translates to finding vector weights $\\alpha$:
$$\\alpha = (K + \\lambda n I)^{-1}Y$$

Using `scipy.linalg.solve((K + lambda * n * I), Y)`, we compute the optimal linear boundary in the higher-dimensional space with inherent numerical stability.

### The Failures of Global Metric Interpolation (Linear & RBF)

Our initial tests mapped raw $3072$-dimensional flattened image vectors into standard kernels:

- **Linear Kernel** ($K(x,x') = xx'^T$): Achieved bare baseline (~15%). High-dimensional space lacks linear separability for spatial pixel clusters.
- **RBF / Gaussian Kernel** ($K(x,x') = \\exp(-\\frac{|x-x'|^2}{2\\sigma^2})$): Failed completely (~8%). High-dimensional Euclidean distances suffer from the "curse of dimensionality", where distance metrics between arrays of 3,072 pixels collapse to mean averages, nullifying the spatial separation of the Gaussian.

## 2. Next Hypothesis: Spatial / Convolutional Kernels (Patch-Based)

As introduced logically in the *Machine Learning with Kernel Methods* course slides (by A. Rudi, M. Arbel, J. Mairal, J.P. Vert), global distances ruin localized invariance.

**Implemented Architecture (Patch Kernel):**
Instead of comparing full 3,072-dim vectors:

1. We reshape the flat arrays back to 2D image geometries ($32 \\times 32 \\times 3$).
1. Extract overlapping patches / N-grams (e.g., $3 \\times 3$ zones).
1. The Gram Matrix $K(x,x')$ becomes the aggregation (sum) of the local dot-products between all patches of $x$ against $x'$, effectively introducing *translation invariance* (similar to Convolutional Neural Networks) into the Reproducing Kernel Hilbert Space (RKHS).

*This systematically circumvents the dimensional spatial collapse while avoiding external CNN library usage.*

## 3. Histogram of Oriented Gradients (HOG) Kernels

Raw pixel patches still encode intensity rather than structure. To extract *shape and edge information*, we implemented a from-scratch HOG feature extraction pipeline.

**HOG Feature Extraction:**
For each image, we compute gradient magnitudes and orientations via central differences:
$$g_x = I\_{:, x+1} - I\_{:, x-1}, \\quad g_y = I\_{y+1, :} - I\_{y-1, :}$$
$$m = \\sqrt{g_x^2 + g_y^2}, \\quad \\theta = \\arctan2(g_y, g_x) \\mod \\pi$$

The image is divided into non-overlapping cells (e.g., $4 \\times 4$ pixels). Within each cell, gradient magnitudes are accumulated into $n\_\\text{bins}$ orientation bins over $\[0, \\pi)$ (unsigned gradients). Overlapping blocks of $2 \\times 2$ cells are then L2-normalized, producing local contrast-invariant descriptors.

**Color HOG:** Applying HOG independently to each RGB channel and concatenating the descriptors preserves color gradient information lost by grayscale conversion, yielding $3 \\times$ richer features.

### Kernels on HOG Features

With HOG descriptors $h(x) \\in \\mathbb{R}^D$, we define kernels in feature space:

- **Polynomial:** $K(x, x') = (h(x)^T h(x') + c)^d$ — captures higher-order interactions between gradient bins. Best result: **color HOG polynomial** with $d=5$, $\\lambda = 10^{-5}$ achieving **56.4%** validation accuracy.
- **RBF:** $K(x, x') = \\exp\\left(-\\frac{|h(x) - h(x')|^2}{2\\sigma^2}\\right)$ — works much better on HOG features (low-dimensional, well-separated) than on raw pixels.
- **Chi-squared:** $K(x, x') = \\exp\\left(-\\gamma \\sum_i \\frac{(h_i(x) - h_i(x'))^2}{h_i(x) + h_i(x') + \\varepsilon}\\right)$ — theoretically optimal for histogram-valued features, exploiting the distributional nature of HOG bins. Implemented for both grayscale and **per-channel color HOG** (`color_hog_chi2_kernel`).
- **Histogram intersection:** $K(x, x') = \\sum_i \\min(h_i(x), h_i(x'))$ — non-parametric similarity between histograms. Also available as a **color HOG** variant (`color_hog_intersection_kernel`), which leverages the richer per-channel descriptor.

### Kernel Normalization (Cosine)

To make kernels invariant to feature magnitude, we apply cosine normalization:
$$\\tilde{K}(x, x') = \\frac{K(x, x')}{\\sqrt{K(x,x) \\cdot K(x',x')}}$$

This is equivalent to projecting feature maps to the unit sphere, ensuring $\\tilde{K}(x,x) = 1$.

**Implementation:** both `KernelRidgeClassifier` and `KernelSVM` accept a `normalize_kernel=True` flag. During `fit`, the training Gram matrix diagonal is stored; during `predict`, the test self-kernel diagonal is computed to apply full cosine normalization:
$$\\tilde{K}\_\\text{test}[i,j] = \\frac{K\_\\text{test}[i,j]}{\\sqrt{K(x_i, x_i) \\cdot K(x_j, x_j)}}$$

## 4. Combined Kernels (Multiple Kernel Learning)

Different kernels capture complementary aspects (shape, texture, spatial structure). We combine them via weighted sums:
$$K\_\\text{comb}(x, x') = \\sum_i w_i K_i(x, x')$$

This remains a valid (positive semi-definite) kernel as long as all $w_i \\geq 0$. The YAML experiment configs allow systematic search over kernel combinations and weight allocations.

**Multi-scale HOG:** A key combination strategy is to mix color HOG descriptors computed at different cell sizes (e.g., $2 \\times 2$, $4 \\times 4$, $8 \\times 8$ pixels). Finer cells encode local edges and textures; coarser cells capture broader structural patterns. Example config: `combined_color_hog_3scale.yaml` (weights 0.5 / 0.3 / 0.2).

## 5. Classifier Choice: Ridge vs. SVM

**Kernel Ridge Regression** minimizes a squared loss, which spreads influence uniformly over all training points. **Kernel SVM** instead minimizes hinge loss, which is zero for correctly-classified points far from the boundary — focusing capacity on *support vectors* near the decision boundary. For classification tasks (where only the sign of the score matters), hinge loss is theoretically better aligned.

Both classifiers are accessible via the `classifier:` field in any YAML experiment config:

```yaml
classifier: "svm"   # or "ridge" (default)
```

## 6. Data Augmentation

For kernel methods, larger training sets directly reduce generalization error since the Gram matrix grows. Horizontal flips are the simplest label-preserving augmentation for natural images: CIFAR-10 categories (airplanes, cars, etc.) are symmetric under left–right reflection.

**Implementation:** `augment_with_flips(X, y)` in `data.py` reshapes the flat $(N, C \\cdot H \\cdot W)$ array to $(N, C, H, W)$, reverses the width axis, and concatenates back:
$$X\_\\text{aug} = [X ; \\text{flip}(X)], \\quad y\_\\text{aug} = [y ; y]$$

The repository now resolves augmentation through a shared policy layer in `data.py`, so local evaluation and full-data submission runs use the same augmentation logic. Each experiment config can declare an `augmentation:` section, and `evaluate.py` can still override that policy from the CLI for controlled ablations.

Example:

```yaml
augmentation:
  flips: true
  crops:
    enabled: false
  jitter:
    enabled: false
```

This change removes a previous source of drift where the submission path applied flips implicitly while local evaluation could be run without the same augmentation policy.

## 7. Cross-Validation Strategy

A single 80/20 split is fast but variance-prone — one unlucky split can mislead hyperparameter selection by ±1–2%. $k$-fold cross-validation partitions the full training set into $k$ folds, trains on $k-1$ folds and validates on the remaining one, cycling through all $k$ configurations:
$$\\text{CV}\_k = \\frac{1}{k}\\sum\_{i=1}^k \\text{acc}(f\_{-i}, \\text{fold}\_i)$$

Run via `--kfold 5` in `evaluate.py`. The mean and standard deviation across folds are reported to surface overfitting risks.

The same script also supports a `--full-data` mode for the final submission path: one validated config is retrained on the full available training set, then used to generate `Yte.csv`. This keeps evaluation and submission on the same code path rather than maintaining separate experiment and production scripts.

## 8. Convolutional Kernel Networks (CKN)

The HOG pipeline remained the strongest handcrafted representation, but it saturates once polynomial interactions on gradient histograms are exhausted. To introduce learned local invariances without leaving the kernel-method setting, we implemented a **two-layer Convolutional Kernel Network** using Nystr\\u00f6m approximations of Gaussian patch kernels.

### Nystr\\u00f6m Approximation of Patch Kernels

Given normalized patch vectors $p \\in \\mathbb{R}^D$, we define a Gaussian kernel
$$k(p, q) = \\exp\\left(-\\frac{|p-q|^2}{2\\sigma^2}\\right).$$

Instead of forming the full patch-level Gram matrix over millions of extracted patches, we sample a set of anchor patches $Z = {z_1, \\dots, z_m}$ and approximate the implicit feature map by
$$\\phi(p) \\approx k(p, Z) K(Z, Z)^{-1/2},$$
where $k(p, Z) \\in \\mathbb{R}^m$ contains similarities between patch $p$ and the anchor bank. This preserves the local nonlinear geometry while keeping the representation tractable.

### Two-Layer Architecture

The implemented pipeline mirrors a shallow convolutional network inside the RKHS:

1. Extract overlapping RGB patches from each $32 \\times 32$ image.
1. L2-normalize each patch and project it through the first Nystr\\u00f6m map.
1. Reshape the projected patch responses into spatial feature maps and apply average pooling.
1. Extract second-layer patches from those pooled feature maps.
1. Project them through a second Nystr\\u00f6m map and globally average pool the responses.

This yields a final image descriptor $c(x) \\in \\mathbb{R}^{m_2}$ that is L2-normalized before entering a polynomial kernel:
$$K\_{\\text{CKN}}(x, x') = (c(x)^T c(x') + c_0)^d.$$

The implementation fits the Nystr\\u00f6m anchors on the reference set only and caches the resulting extractor so that training and test Gram computations reuse the same representation. Mini-batch projection is necessary to avoid out-of-memory failures when stride 1 produces hundreds of patches per image.

### Why Pure CKN Was Not Enough

Standalone CKN reached only about $54%$ validation accuracy, below the best Color HOG model. The learned local kernel features capture texture and shape, but on this small training set they are less discriminative than strong gradient histograms for class-level semantics. In practice, the CKN Gram matrix also had a narrow dynamic range, which limited separation power when used alone.

## 9. Why HOG + CKN Worked Better Than Either Alone

Directly summing HOG and CKN Gram matrices was unstable because the polynomial HOG Gram operated at a much larger numerical scale than the CKN Gram. Cosine normalization fixed part of that issue and raised validation accuracy to about $63.0%$, but the best result came from combining the representations before the kernel stage.

Let $h(x)$ denote the L2-normalized Color HOG descriptor and $c(x)$ the L2-normalized CKN descriptor. We form
$$f(x) = [w\_{\\text{hog}} h(x) ; (1 - w\_{\\text{hog}}) c(x)]$$
and apply a polynomial kernel on the concatenated feature vector:
$$K\_{\\text{concat}}(x, x') = (f(x)^T f(x') + c_0)^d.$$

This feature-level fusion is stronger than Gram-level averaging because the polynomial kernel can model cross-interactions between HOG and CKN coordinates. The best observed setting used $w\_{\\text{hog}} = 0.3$, degree $d=5$, $\\sigma_1 = \\sigma_2 = 0.6$, and $\\lambda = 10^{-5}$, reaching roughly $63.2%-63.5%$ validation accuracy.

## 10. Wavelet Scattering Transform

To complement the gradient-based (HOG) and learned (CKN) features, we implemented a **scattering transform** using Gabor wavelets. The scattering transform computes a cascade of wavelet modulus operations that are provably stable to small deformations — a property that neither HOG nor CKN guarantee.

### Architecture

Given an image $x$, Gabor filters $\\psi\_{j,\\ell}$ at $J$ scales and $L$ orientations define:

- **Zero-order:** $S_0 x = x * \\phi$ (spatial average)
- **First-order:** $S_1 x\_{j,\\ell} = |x * \\psi\_{j,\\ell}| * \\phi$ (wavelet modulus + pooling)
- **Second-order:** $S_2 x\_{j_1, \\ell_1, j_2, \\ell_2} = ||x * \\psi\_{j_1,\\ell_1}| * \\psi\_{j_2,\\ell_2}| * \\phi$ (cascaded, $j_2 > j_1$)

First-order coefficients capture edges and textures at multiple scales; second-order coefficients recover inter-scale correlations lost by the modulus. The implementation uses FFT-based convolution for efficiency and processes images in configurable batches.

With $J=2, L=8$: first-order produces ~7683 features per image; enabling `order=2` adds second-order coefficients for ~19971 total.

### Standalone Performance

Scattering features alone with a polynomial kernel achieved ~55.6% validation accuracy — below HOG but capturing orthogonal information (multi-scale oscillatory patterns vs. gradient histograms).

## 11. Covariance Descriptors

We implemented **local covariance descriptors** that capture second-order statistics of pixel-level features within spatial cells.

For each cell, we compute a feature vector at each pixel containing $[I_r, I_g, I_b, |I_x|, |I_y|, |I\_{xx}|, |I\_{yy}|, \\sqrt{I_x^2 + I_y^2}]$ (8 features), then extract the upper triangle of the $8 \\times 8$ covariance matrix, producing 36 values per cell.

This captures color-gradient correlations and texture interactions that HOG, scattering, and CKN each miss — for example, the covariance between blue channel intensity and horizontal gradient magnitude distinguishes sky from water in a way that gradient histograms alone cannot.

## 12. Multi-Feature Concatenation

### Triple Concat: HOG + Scattering + CKN

The breakthrough came from concatenating three complementary feature families before applying a polynomial kernel:
$$f(x) = [w\_{\\text{hog}} h(x) ; w\_{\\text{scat}} s(x) ; w\_{\\text{ckn}} c(x)]$$
$$K(x, x') = (f(x)^T f(x') + c_0)^d$$

The polynomial kernel on the concatenated vector captures cross-interactions between gradient, wavelet, and learned features. Best result: $w\_{\\text{hog}}=0.05, w\_{\\text{scat}}=0.10, d=3$ with 2-layer CKN — achieving **67.0% validation accuracy**, a +3.5pp improvement over HOG+CKN alone.

Note: 3-layer CKN + scattering exceeds memory, but 2-layer CKN + scattering works well and outperforms 3-layer CKN alone.

### Quad Concat: HOG + Scattering + Covariance + CKN

Extends the triple concat with covariance descriptors, adding a fourth independent feature stream that captures second-order local statistics.

## 13. Multiple Kernel Learning (MKL)

Instead of manually tuning feature concatenation weights, we implemented **SimpleMKL-style gradient descent** for automatic weight learning. Given $M$ base kernels $K_1, \\dots, K_M$, MKL learns a convex combination:
$$K\_{\\text{MKL}} = \\sum\_{m=1}^M \\eta_m K_m, \\quad \\eta_m \\geq 0, \\quad \\sum_m \\eta_m = 1$$

The weights are updated by projected gradient descent on the probability simplex:
$$\\eta_m \\leftarrow \\eta_m - \\text{lr} \\cdot \\frac{\\partial L}{\\partial \\eta_m}$$
where $\\frac{\\partial L}{\\partial \\eta_m} = -\\text{tr}(\\alpha \\alpha^T K_m)$ for ridge regression.

Each base kernel is cosine-normalized ($K(x,x) = 1$) before combination to ensure comparable scales. The system computes individual Gram matrices for HOG, scattering, covariance, and CKN features, then lets MKL discover the optimal blend automatically.

## 14. Current Outcome

As of the latest experiments, the **quad concat HOG + Scattering(J=3) + Covariance + CKN** model reaches **70.1%** local validation accuracy with weights $w\_{\\text{hog}}=0.05$, $w\_{\\text{scat}}=0.08$, $w\_{\\text{cov}}=0.05$ (CKN gets the remaining $0.82$). On the public leaderboard this achieves **69.4%**, placing **#1** out of 22 teams (2nd place: 68.5%).

Key findings from ablations:

- Second-order scattering (order=2) hurts performance (67.8% vs 70.1%) — too many features for the sample size causes overfitting.
- Larger CKN layer-2 (768 components vs 512) provides no gain (69.5%).
- MKL-based automatic weight learning is impractical at scale ($50 \\times 8000^2$ linear solves). Feature-level concatenation with tuned weights outperforms.
- The optimal weighting strongly favors CKN features, with small but significant contributions from scattering and covariance descriptors.

## 15. Scalable Training Lane

The repository now includes a separate scalable path designed to test whether additional gains are hidden behind the dense-kernel sample-count limit.

Instead of forming a full Gram matrix, this path first builds an explicit feature vector from the strongest handcrafted families, then applies Random Fourier Features (RFF) and solves ridge regression in primal form. Two explicit feature stacks are currently supported:

- **HOG + Scattering + Covariance** via `feature_type="hog_scat_cov"`
- **HOG + Scattering + Covariance + CKN** via `feature_type="hog_scat_cov_ckn"`

In both cases, each family is normalized independently before weighted concatenation, preserving the semantics of the strong late-stage handcrafted pipeline while avoiding the $O(N^2)$ memory cost of dense kernel storage.

This does not reproduce the exact polynomial-kernel geometry of the leaderboard model. That is intentional: the scalable lane is meant to answer a different question, namely whether larger effective training sets, heavier augmentation, and full-data retraining in a primal approximation regime can recover or exceed the dense-kernel advantage.

The corresponding configs are:

- `configs/experiments/rff_hog_scat_cov.yaml`
- `configs/experiments/rff_hog_scat_cov_ckn.yaml`

## 16. Late Fusion And Objective Variants

The repository now also includes a true late-fusion baseline over the four strongest feature families. Instead of concatenating HOG, scattering, covariance, and CKN features before a single polynomial kernel, the late-fusion kernel computes four separate polynomial kernels, cosine-normalizes each one exactly, and then combines them with non-negative weights.

This is exposed via:

- `configs/experiments/late_fusion_hog_scat_cov_ckn.yaml`

To test whether the current one-vs-rest objective is part of the remaining gap, the same late-fusion kernel is also available with a one-vs-one ridge classifier:

- `configs/experiments/late_fusion_hog_scat_cov_ckn_ovo.yaml`

This provides a lower-risk multiclass alternative before attempting a more complex joint multiclass objective.

The MKL path was also tightened so test-time normalization can use exact self-kernels when available rather than a train-side-only approximation.

## 18. Mixup Virtual Sample Generation

To further exploit the finite training set, the repository now supports **Mixup** augmentation — a form of virtual sample generation that creates new training points by linearly interpolating between pairs of existing images:

$$x_\text{mix} = \lambda x_i + (1 - \lambda) x_j, \quad \lambda \sim \text{Beta}(\alpha, \alpha)$$

Because the downstream kernel classifiers use one-hot integer labels rather than soft targets, a **hard-label** strategy is applied: the mixed image inherits the label of the dominant image (the one with weight $\lambda \geq 0.5$).

**Why Mixup helps kernel methods:**

- It acts as a data-dependent regularizer: mixed images lie strictly *between* training points, encouraging smoother decision boundaries in the RKHS.
- Small $\alpha$ values (e.g. $0.1$–$0.2$) produce weights concentrated near 0 or 1, so the virtual samples remain close to real data distributions.
- The augmented dataset size scales linearly with `n_mixes`, allowing a controlled compute vs. regularization trade-off.

**Implementation:** `augment_with_mixup(X, y, n_mixes, alpha, seed)` in `data.py`. Fully integrated into the shared `apply_augmentations` policy:

```yaml
augmentation:
  flips: true
  mixup:
    enabled: true
    n_mixes: 1
    alpha: 0.2
```

Dedicated configs:

- `configs/experiments/hog_scat_j3_ckn_cov_mixup.yaml` — best model with Mixup (flips + Mixup)
- `configs/experiments/hog_scat_j3_ckn_cov_fullaugs.yaml` — best model with all augmentations (flips + crops + jitter)

## 19. k-Fold Cross-Validation for MKL

The `run_kfold_experiment` path in `evaluate.py` previously only supported standard kernel classifiers. It now also handles `MKLRidgeClassifier` correctly: per-fold individual Gram matrices are computed via `compute_individual_grams`, the MKL classifier is fitted on those matrices, and test-time predictions use `predict_from_grams`. This brings MKL into the same k-fold evaluation harness as all other classifiers:

```bash
python -m scripts.evaluate \
    --config configs/experiments/mkl_hogckn_scat.yaml \
    --kfold 5
```

## 20. ZCA As An Explicit Experimental Branch

ZCA whitening remains available, but it is now treated as an explicit branch rather than an assumed preprocessing improvement.

It is only exposed through the dedicated experimental config:

- `configs/experiments/rff_raw_zca.yaml`

This design is deliberate. ZCA can be reasonable for raw-pixel or raw-RFF baselines, but it should not be inserted blindly ahead of HOG, scattering, covariance, or CKN pipelines, because those representations rely on natural image statistics that whitening can distort.
