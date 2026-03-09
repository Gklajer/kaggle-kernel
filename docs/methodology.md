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
- **Chi-squared:** $K(x, x') = \\exp\\left(-\\gamma \\sum_i \\frac{(h_i(x) - h_i(x'))^2}{h_i(x) + h_i(x')}\\right)$ — theoretically optimal for histogram-valued features, exploiting the distributional nature of HOG bins.
- **Histogram intersection:** $K(x, x') = \\sum_i \\min(h_i(x), h_i(x'))$ — non-parametric similarity between histograms.

### Kernel Normalization (Cosine)

To make kernels invariant to feature magnitude, we apply cosine normalization:
$$\\tilde{K}(x, x') = \\frac{K(x, x')}{\\sqrt{K(x,x) \\cdot K(x',x')}}$$

This is equivalent to projecting feature maps to the unit sphere, ensuring $\\tilde{K}(x,x) = 1$.

## 4. Combined Kernels (Multiple Kernel Learning)

Different kernels capture complementary aspects (shape, texture, spatial structure). We combine them via weighted sums:
$$K\_\\text{comb}(x, x') = \\sum_i w_i K_i(x, x')$$

This remains a valid (positive semi-definite) kernel as long as all $w_i \\geq 0$. The YAML experiment configs allow systematic search over kernel combinations and weight allocations.
