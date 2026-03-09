"""Mathematical Kernel Functions mapping inputs to high-dimensional dot-products."""

from typing import Callable

import numpy as np


def linear_kernel(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    """
    Computes the linear kernel (standard dot product) between two datasets.

    Args:
        X1: Array of shape (n_samples_1, n_features)
        X2: Array of shape (n_samples_2, n_features)

    Returns:
        Gram matrix of shape (n_samples_1, n_samples_2)
    """
    return X1 @ X2.T


def rbf_kernel(X1: np.ndarray, X2: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Computes the Radial Basis Function (Gaussian) kernel.

    Args:
        X1: Array of shape (n_samples_1, n_features)
        X2: Array of shape (n_samples_2, n_features)
        sigma: Standard deviation of the Gaussian

    Returns:
        Gram matrix of shape (n_samples_1, n_samples_2)
    """
    # Optimized squared euclidean distance algorithm: ||x - y||^2 = ||x||^2 + ||y||^2 - 2x^T y
    sq_dists = (
        np.sum(X1**2, axis=1).reshape(-1, 1) + np.sum(X2**2, axis=1) - 2 * (X1 @ X2.T)
    )
    return np.exp(-sq_dists / (2 * sigma**2))


def extract_patches(
    X: np.ndarray,
    image_shape: tuple = (3, 32, 32),
    patch_shape: tuple = (3, 8, 8),
    stride: int = 8,
) -> np.ndarray:
    """
    Extracts overlapping patches from flattened image arrays.

    Args:
        X: Flattened images array of shape (n_samples, C * H * W)
        image_shape: Tuple of spatial dimensions (C, H, W)
        patch_shape: Tuple of patch dimensions (C, p_h, p_w)
        stride: Integer stride controlling patch overlap and step

    Returns:
        Patches extracted, reshaped to (n_samples, n_patches, patch_dim)
    """
    images = X.reshape(-1, *image_shape)

    out_h = (image_shape[1] - patch_shape[1]) // stride + 1
    out_w = (image_shape[2] - patch_shape[2]) // stride + 1

    shape = (images.shape[0], 1, out_h, out_w, *patch_shape)
    strides = (
        images.strides[0],
        images.strides[1],
        images.strides[2] * stride,
        images.strides[3] * stride,
        images.strides[1],
        images.strides[2],
        images.strides[3],
    )

    patches = np.lib.stride_tricks.as_strided(images, shape=shape, strides=strides)
    return patches.reshape(images.shape[0], -1, np.prod(patch_shape))


def patch_rbf_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    sigma: float = 10.0,
    patch_size: int = 8,
    stride: int = 8,
) -> np.ndarray:
    """
    Computes a spatially shifting Convolutional/Patch RBF Kernel.
    Instead of directly checking global euclidean distance, computes localized
    RBF between sub-image patches and aggregates them spatially.
    """
    patch_shape = (3, patch_size, patch_size)

    P1 = extract_patches(X1, patch_shape=patch_shape, stride=stride)
    P2 = extract_patches(X2, patch_shape=patch_shape, stride=stride)

    N, n_p1, _ = P1.shape
    M, n_p2, _ = P2.shape

    P1_sq = np.sum(P1**2, axis=-1)
    P2_sq = np.sum(P2**2, axis=-1)

    K = np.zeros((N, M))
    gamma = 1.0 / (2 * sigma**2)

    for i in range(N):
        dots = P2 @ P1[i].T
        sq_dists = P1_sq[i].reshape(1, 1, n_p1) + P2_sq.reshape(M, n_p2, 1) - 2 * dots
        k_blocks = np.exp(-gamma * sq_dists)
        K[i, :] = k_blocks.sum(axis=(1, 2))

    return K


def patch_matching_kernel(
    X1: np.ndarray, X2: np.ndarray, patch_size: int = 8, stride: int = 8
) -> np.ndarray:
    """
    Computes kernel summing dot products of strictly geographically matching patches.
    """
    patch_shape = (3, patch_size, patch_size)

    P1 = extract_patches(X1, patch_shape=patch_shape, stride=stride)
    P2 = extract_patches(X2, patch_shape=patch_shape, stride=stride)

    N, n_p1, D = P1.shape
    M, n_p2, _ = P2.shape

    # We only match corresponding patches, so n_p1 == n_p2 is necessary.
    # P1: (N, P, D), P2: (M, P, D)
    # Target: K[i, j] = sum_p dot(P1[i, p], P2[j, p])
    # Equivalently, K = P1_flat @ P2_flat.T !
    return X1 @ X2.T


def patch_matching_rbf_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    sigma: float = 10.0,
    patch_size: int = 8,
    stride: int = 4,
) -> np.ndarray:
    """
    Computes RBF on spatially matching patches and sums them up.
    This prevents single noisy features from destroying the global euclidean distance measure.
    """
    patch_shape = (3, patch_size, patch_size)

    P1 = extract_patches(X1, patch_shape=patch_shape, stride=stride)
    P2 = extract_patches(X2, patch_shape=patch_shape, stride=stride)

    N, P, D = P1.shape
    M, P, D = P2.shape

    K = np.zeros((N, M))
    gamma = 1.0 / (2 * sigma**2)

    for p in range(P):
        p1 = P1[:, p, :]
        p2 = P2[:, p, :]

        sq_dists = (
            np.sum(p1**2, axis=1).reshape(-1, 1)
            + np.sum(p2**2, axis=1)
            - 2 * (p1 @ p2.T)
        )
        K += np.exp(-gamma * sq_dists)

    return K


def patch_polynomial_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    d: int = 2,
    c: float = 1.0,
    patch_size: int = 8,
    stride: int = 4,
) -> np.ndarray:
    """
    Computes Polynomial kernel mapped over all overlapping patches.
    Robust to specific pixel locations and doesn't require complex variance tuning.
    """
    patch_shape = (3, patch_size, patch_size)

    P1 = extract_patches(X1, patch_shape=patch_shape, stride=stride)
    P2 = extract_patches(X2, patch_shape=patch_shape, stride=stride)

    N, P1_n, D = P1.shape
    M, P2_n, D = P2.shape

    K = np.zeros((N, M))

    for i in range(N):
        dots = P2 @ P1[i].T
        k_blocks = (dots + c) ** d
        K[i, :] = k_blocks.sum(axis=(1, 2))

    return K


def normalize_kernel(K: np.ndarray) -> np.ndarray:
    """
    Normalizes a Gram matrix so that K[i,i] = 1 for all i (cosine normalization).
    This is equivalent to computing the kernel in normalized feature space.

    Args:
        K: Gram matrix of shape (n, m)

    Returns:
        Normalized Gram matrix of shape (n, m)
    """
    # diag_sqrt[i] = sqrt(K[i,i]) for training matrix (assumes K is square here for diag)
    # For rectangular (test) kernels, caller must pass pre-computed diag
    diag = np.sqrt(np.diag(K))
    diag = np.where(diag == 0, 1.0, diag)
    return K / np.outer(diag, diag)


def extract_hog_features(
    X: np.ndarray,
    image_shape: tuple = (3, 32, 32),
    cell_size: int = 4,
    n_bins: int = 9,
    block_size: int = 2,
) -> np.ndarray:
    """
    Extracts Histogram of Oriented Gradients (HOG) features from flattened images.

    Args:
        X: Flattened images of shape (n_samples, C * H * W)
        image_shape: (C, H, W) tuple
        cell_size: Pixel size of each HOG cell
        n_bins: Number of orientation bins (unsigned gradients over [0, pi))
        block_size: Number of cells per block side for L2 normalization

    Returns:
        HOG feature matrix of shape (n_samples, n_hog_features)
    """
    C, H, W = image_shape
    images = X.reshape(-1, C, H, W)
    N = images.shape[0]

    # Convert to grayscale by averaging channels
    gray = images.mean(axis=1)  # (N, H, W)

    # Compute gradients using central differences
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
    gy[:, 1:-1, :] = gray[:, 2:, :] - gray[:, :-2, :]

    magnitudes = np.sqrt(gx**2 + gy**2)
    orientations = (np.arctan2(gy, gx) % np.pi) / np.pi * n_bins  # [0, n_bins)

    n_cells_h = H // cell_size
    n_cells_w = W // cell_size

    # Build per-cell histogram using bincount
    cell_hists = np.zeros((N, n_cells_h, n_cells_w, n_bins))
    bin_idx = orientations.astype(int).clip(0, n_bins - 1)

    for r in range(n_cells_h):
        for cc in range(n_cells_w):
            r0, r1 = r * cell_size, (r + 1) * cell_size
            c0, c1 = cc * cell_size, (cc + 1) * cell_size
            for b in range(n_bins):
                mask = bin_idx[:, r0:r1, c0:c1] == b
                cell_hists[:, r, cc, b] = (magnitudes[:, r0:r1, c0:c1] * mask).sum(
                    axis=(1, 2)
                )

    # Block normalization (L2-Hys)
    n_blocks_h = n_cells_h - block_size + 1
    n_blocks_w = n_cells_w - block_size + 1
    features = []

    for r in range(n_blocks_h):
        for cc in range(n_blocks_w):
            block = cell_hists[:, r : r + block_size, cc : cc + block_size, :]
            block = block.reshape(N, -1)
            norm = np.linalg.norm(block, axis=1, keepdims=True) + 1e-6
            features.append(block / norm)

    return np.concatenate(features, axis=1)


def extract_color_hog_features(
    X: np.ndarray,
    image_shape: tuple = (3, 32, 32),
    cell_size: int = 4,
    n_bins: int = 9,
    block_size: int = 2,
) -> np.ndarray:
    """
    Extracts HOG features per color channel and concatenates them.
    Preserves color information lost by grayscale conversion.

    Args:
        X: Flattened images of shape (n_samples, C * H * W)
        image_shape: (C, H, W) tuple
        cell_size: Pixel size of each HOG cell
        n_bins: Number of orientation bins
        block_size: Number of cells per block side for L2 normalization

    Returns:
        Color HOG feature matrix of shape (n_samples, C * n_hog_features)
    """
    C, H, W = image_shape
    images = X.reshape(-1, C, H, W)
    N = images.shape[0]

    channel_features = []
    for ch in range(C):
        gray = images[:, ch, :]  # (N, H, W)

        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        gy[:, 1:-1, :] = gray[:, 2:, :] - gray[:, :-2, :]

        magnitudes = np.sqrt(gx**2 + gy**2)
        orientations = (np.arctan2(gy, gx) % np.pi) / np.pi * n_bins

        n_cells_h = H // cell_size
        n_cells_w = W // cell_size

        cell_hists = np.zeros((N, n_cells_h, n_cells_w, n_bins))
        bin_idx = orientations.astype(int).clip(0, n_bins - 1)

        for r in range(n_cells_h):
            for cc in range(n_cells_w):
                r0, r1 = r * cell_size, (r + 1) * cell_size
                c0, c1 = cc * cell_size, (cc + 1) * cell_size
                for b in range(n_bins):
                    mask = bin_idx[:, r0:r1, c0:c1] == b
                    cell_hists[:, r, cc, b] = (magnitudes[:, r0:r1, c0:c1] * mask).sum(
                        axis=(1, 2)
                    )

        n_blocks_h = n_cells_h - block_size + 1
        n_blocks_w = n_cells_w - block_size + 1
        feats = []
        for r in range(n_blocks_h):
            for cc in range(n_blocks_w):
                block = cell_hists[:, r : r + block_size, cc : cc + block_size, :]
                block = block.reshape(N, -1)
                norm = np.linalg.norm(block, axis=1, keepdims=True) + 1e-6
                feats.append(block / norm)

        channel_features.append(np.concatenate(feats, axis=1))

    return np.concatenate(channel_features, axis=1)


def color_hog_polynomial_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    d: int = 5,
    c: float = 1.0,
    **hog_kwargs,
) -> np.ndarray:
    """
    Polynomial kernel on per-channel color HOG features (3x richer than grayscale HOG).

    Args:
        X1: Flattened images of shape (n_samples_1, C*H*W)
        X2: Flattened images of shape (n_samples_2, C*H*W)
        d: Polynomial degree
        c: Inhomogeneous bias
        **hog_kwargs: Forwarded to extract_color_hog_features

    Returns:
        Gram matrix of shape (n_samples_1, n_samples_2)
    """
    H1 = extract_color_hog_features(X1, **hog_kwargs)
    H2 = extract_color_hog_features(X2, **hog_kwargs)
    return (H1 @ H2.T + c) ** d


def color_hog_chi2_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    gamma: float = 1.0,
    **hog_kwargs,
) -> np.ndarray:
    """
    Exponentiated chi-squared kernel on per-channel color HOG features.
    Theoretically optimal for histogram-valued features; extends hog_chi2_kernel
    to the full RGB color descriptor for richer gradient representations.

    K(h1, h2) = exp(-gamma * sum_i (h1_i - h2_i)^2 / (h1_i + h2_i + eps))

    Args:
        X1: Flattened images of shape (n_samples_1, C*H*W)
        X2: Flattened images of shape (n_samples_2, C*H*W)
        gamma: Scaling factor for chi-squared distance
        **hog_kwargs: Forwarded to extract_color_hog_features

    Returns:
        Gram matrix of shape (n_samples_1, n_samples_2)
    """
    H1 = extract_color_hog_features(X1, **hog_kwargs)
    H2 = extract_color_hog_features(X2, **hog_kwargs)
    N = H1.shape[0]
    M = H2.shape[0]
    K = np.zeros((N, M))
    for i in range(N):
        diff = H1[i] - H2  # (M, D)
        sumh = H1[i] + H2 + 1e-10  # (M, D)
        K[i] = np.exp(-gamma * np.sum(diff**2 / sumh, axis=1))
    return K


def color_hog_intersection_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    **hog_kwargs,
) -> np.ndarray:
    """
    Histogram intersection kernel on per-channel color HOG features.
    Non-parametric similarity measure that extends hog_intersection_kernel
    to the full RGB color descriptor.

    K(h1, h2) = sum_i min(h1_i, h2_i)

    Args:
        X1: Flattened images of shape (n_samples_1, C*H*W)
        X2: Flattened images of shape (n_samples_2, C*H*W)
        **hog_kwargs: Forwarded to extract_color_hog_features

    Returns:
        Gram matrix of shape (n_samples_1, n_samples_2)
    """
    H1 = extract_color_hog_features(X1, **hog_kwargs)
    H2 = extract_color_hog_features(X2, **hog_kwargs)
    N = H1.shape[0]
    M = H2.shape[0]
    K = np.zeros((N, M))
    for i in range(N):
        K[i] = np.sum(np.minimum(H1[i], H2), axis=1)
    return K


def hog_rbf_kernel(
    X1: np.ndarray, X2: np.ndarray, sigma: float = 1.0, **hog_kwargs
) -> np.ndarray:
    """
    Computes RBF kernel on HOG features extracted from images.

    Args:
        X1: Flattened images of shape (n_samples_1, C*H*W)
        X2: Flattened images of shape (n_samples_2, C*H*W)
        sigma: Bandwidth of the Gaussian kernel
        **hog_kwargs: Additional arguments forwarded to extract_hog_features

    Returns:
        Gram matrix of shape (n_samples_1, n_samples_2)
    """
    H1 = extract_hog_features(X1, **hog_kwargs)
    H2 = extract_hog_features(X2, **hog_kwargs)
    return rbf_kernel(H1, H2, sigma=sigma)


def hog_polynomial_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    d: int = 2,
    c: float = 1.0,
    **hog_kwargs,
) -> np.ndarray:
    """
    Computes polynomial kernel on HOG features extracted from images.

    Args:
        X1: Flattened images of shape (n_samples_1, C*H*W)
        X2: Flattened images of shape (n_samples_2, C*H*W)
        d: Degree of the polynomial
        c: Inhomogeneous bias term
        **hog_kwargs: Additional arguments forwarded to extract_hog_features

    Returns:
        Gram matrix of shape (n_samples_1, n_samples_2)
    """
    H1 = extract_hog_features(X1, **hog_kwargs)
    H2 = extract_hog_features(X2, **hog_kwargs)
    return (H1 @ H2.T + c) ** d


def hog_chi2_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    gamma: float = 1.0,
    **hog_kwargs,
) -> np.ndarray:
    """
    Computes the exponentiated chi-squared kernel on HOG features.
    Theoretically optimal for histogram-valued features like HOG.

    K(h1, h2) = exp(-gamma * sum_i (h1_i - h2_i)^2 / (h1_i + h2_i + eps))

    Args:
        X1: Flattened images of shape (n_samples_1, C*H*W)
        X2: Flattened images of shape (n_samples_2, C*H*W)
        gamma: Scaling factor for chi-squared distance
        **hog_kwargs: Forwarded to extract_hog_features

    Returns:
        Gram matrix of shape (n_samples_1, n_samples_2)
    """
    H1 = extract_hog_features(X1, **hog_kwargs)
    H2 = extract_hog_features(X2, **hog_kwargs)
    N, D = H1.shape
    M = H2.shape[0]
    K = np.zeros((N, M))
    for i in range(N):
        diff = H1[i] - H2  # (M, D)
        sumh = H1[i] + H2 + 1e-10  # (M, D)
        K[i] = np.exp(-gamma * np.sum(diff**2 / sumh, axis=1))
    return K


def hog_intersection_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    **hog_kwargs,
) -> np.ndarray:
    """
    Computes the histogram intersection kernel on HOG features.
    K(h1, h2) = sum_i min(h1_i, h2_i)

    Args:
        X1: Flattened images of shape (n_samples_1, C*H*W)
        X2: Flattened images of shape (n_samples_2, C*H*W)
        **hog_kwargs: Forwarded to extract_hog_features

    Returns:
        Gram matrix of shape (n_samples_1, n_samples_2)
    """
    H1 = extract_hog_features(X1, **hog_kwargs)
    H2 = extract_hog_features(X2, **hog_kwargs)
    N = H1.shape[0]
    M = H2.shape[0]
    K = np.zeros((N, M))
    for i in range(N):
        K[i] = np.sum(np.minimum(H1[i], H2), axis=1)
    return K


def combined_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    kernel_funcs: list,
    weights: list,
    kernel_kwargs: list,
) -> np.ndarray:
    """
    Combines multiple kernels as a weighted sum: K = sum_i w_i * K_i(X1, X2).

    Args:
        X1: Input array of shape (n_samples_1, n_features)
        X2: Input array of shape (n_samples_2, n_features)
        kernel_funcs: List of kernel functions
        weights: List of scalar weights (should sum to 1 for convex combo)
        kernel_kwargs: List of dicts with keyword args per kernel

    Returns:
        Combined Gram matrix of shape (n_samples_1, n_samples_2)
    """
    K = None
    for fn, w, kwargs in zip(kernel_funcs, weights, kernel_kwargs):
        Ki = fn(X1, X2, **kwargs)
        K = w * Ki if K is None else K + w * Ki
    return K


def make_combined_kernel(
    kernel_funcs: list, weights: list, kernel_kwargs: list
) -> Callable:
    """
    Factory that returns a combined kernel function compatible with KernelRidgeClassifier.

    Args:
        kernel_funcs: List of kernel callables
        weights: List of scalar weights
        kernel_kwargs: List of kwargs dicts per kernel

    Returns:
        A combined kernel callable (X1, X2) -> Gram matrix
    """

    def _kernel(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        return combined_kernel(X1, X2, kernel_funcs, weights, kernel_kwargs)

    return _kernel
