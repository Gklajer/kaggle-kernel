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

**Upcoming Branch Architecture (Patch Kernel):**
Instead of comparing full 3,072-dim vectors:

1. We will reshape the flat arrays back to 2D image geometries ($32 \\times 32 \\times 3$).
1. Extract overlapping patches / N-grams (e.g., $3 \\times 3$ zones).
1. The Gram Matrix $K(x,x')$ will become the aggregation (sum) of the local dot-products between all patches of $x$ against $x'$, effectively introducing *translation invariance* (similar to Convolutional Neural Networks) into the Reproducing Kernel Hilbert Space (RKHS).

*This will systematically circumvent the dimensional spatial collapse while avoiding external CNN library usage.*
