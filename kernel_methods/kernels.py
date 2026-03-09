"""Mathematical Kernel Functions mapping inputs to high-dimensional dot-products."""

from typing import Callable, Optional

import numpy as np
import scipy.linalg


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


# ---------------------------------------------------------------------------
# Convolutional Kernel Network (CKN)
# ---------------------------------------------------------------------------


def _gaussian_kernel_matrix(X1: np.ndarray, X2: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian kernel between row-sets X1 (n,d) and X2 (m,d)."""
    sq = np.sum(X1**2, axis=1, keepdims=True) + np.sum(X2**2, axis=1) - 2.0 * X1 @ X2.T
    np.maximum(sq, 0.0, out=sq)
    return np.exp(-sq / (2.0 * sigma**2))


def _nystrom_fit(
    patches: np.ndarray,
    n_components: int,
    sigma: float,
    seed: int = 0,
) -> tuple:
    """Fit Nyström anchors from a pool of patches.

    Args:
        patches: (P, D) matrix of patch vectors
        n_components: number of anchor points to sample
        sigma: bandwidth for the Gaussian kernel
        seed: random seed for reproducibility

    Returns:
        (anchors, W_half_inv) where anchors is (n_components, D) and
        W_half_inv is (n_components, n_components), the inverse square root
        of the anchor-anchor kernel matrix.
    """
    rng = np.random.RandomState(seed)
    n = patches.shape[0]
    idx = rng.choice(n, size=min(n_components, n), replace=False)
    anchors = patches[idx].copy()

    K_zz = _gaussian_kernel_matrix(anchors, anchors, sigma)
    K_zz += 1e-6 * np.eye(K_zz.shape[0])

    eigvals, eigvecs = scipy.linalg.eigh(K_zz)
    eigvals = np.maximum(eigvals, 1e-10)
    W_half_inv = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

    return anchors, W_half_inv


def _nystrom_transform(
    patches: np.ndarray,
    anchors: np.ndarray,
    W_half_inv: np.ndarray,
    sigma: float,
    batch_size: int = 10000,
) -> np.ndarray:
    """Project patches onto the Nyström feature space in mini-batches.

    Args:
        patches: (P, D) input patch vectors
        anchors: (n_components, D) anchor points
        W_half_inv: (n_components, n_components)
        sigma: Gaussian bandwidth
        batch_size: Max patches processed at once to cap memory usage

    Returns:
        Projected features of shape (P, n_components)
    """
    P = patches.shape[0]
    n_comp = W_half_inv.shape[1]
    out = np.empty((P, n_comp), dtype=patches.dtype)
    for start in range(0, P, batch_size):
        end = min(start + batch_size, P)
        K_xz = _gaussian_kernel_matrix(patches[start:end], anchors, sigma)
        out[start:end] = K_xz @ W_half_inv
    return out


def _extract_patches_2d(
    feature_maps: np.ndarray,
    patch_size: int,
    stride: int,
) -> tuple:
    """Extract patches from a batch of 2D feature maps.

    Args:
        feature_maps: (N, C, H, W)
        patch_size: spatial size of the patch
        stride: step between patches

    Returns:
        (patches, info) where patches is (N, n_patches, C*pH*pW) and
        info = (out_h, out_w)
    """
    N, C, H, W = feature_maps.shape
    out_h = (H - patch_size) // stride + 1
    out_w = (W - patch_size) // stride + 1

    shape = (N, out_h, out_w, C, patch_size, patch_size)
    strides_arr = (
        feature_maps.strides[0],
        feature_maps.strides[2] * stride,
        feature_maps.strides[3] * stride,
        feature_maps.strides[1],
        feature_maps.strides[2],
        feature_maps.strides[3],
    )
    patches = np.lib.stride_tricks.as_strided(
        feature_maps, shape=shape, strides=strides_arr
    )
    patches = patches.reshape(N, out_h * out_w, C * patch_size * patch_size)
    return patches, (out_h, out_w)


def _spatial_pool(
    feature_maps: np.ndarray,
    pool_size: int,
) -> np.ndarray:
    """Average pooling on 2D feature maps.

    Args:
        feature_maps: (N, C, H, W)
        pool_size: pooling window size

    Returns:
        Pooled maps of shape (N, C, H//pool_size, W//pool_size)
    """
    N, C, H, W = feature_maps.shape
    pH = H // pool_size
    pW = W // pool_size
    # Trim to exact multiple
    trimmed = feature_maps[:, :, : pH * pool_size, : pW * pool_size]
    return trimmed.reshape(N, C, pH, pool_size, pW, pool_size).mean(axis=(3, 5))


class CKNFeatureExtractor:
    """Two-layer Convolutional Kernel Network feature extractor.

    Layer 1: extract small patches from input images, project through Nyström
             approximation with Gaussian kernel, reshape to spatial maps, pool.
    Layer 2: extract patches from Layer 1 maps, project through second Nyström,
             global average pool to produce final feature vectors.
    """

    def __init__(
        self,
        image_shape: tuple = (3, 32, 32),
        # Layer 1
        patch_size_1: int = 3,
        stride_1: int = 2,
        n_components_1: int = 128,
        sigma_1: float = 0.6,
        pool_size_1: int = 2,
        # Layer 2
        patch_size_2: int = 3,
        stride_2: int = 2,
        n_components_2: int = 256,
        sigma_2: float = 0.6,
        pool_size_2: int = 2,
        # Misc
        n_patches_fit: int = 50000,
        batch_size: int = 10000,
        seed: int = 42,
    ):
        self.image_shape = image_shape
        self.patch_size_1 = patch_size_1
        self.stride_1 = stride_1
        self.n_components_1 = n_components_1
        self.sigma_1 = sigma_1
        self.pool_size_1 = pool_size_1

        self.patch_size_2 = patch_size_2
        self.stride_2 = stride_2
        self.n_components_2 = n_components_2
        self.sigma_2 = sigma_2
        self.pool_size_2 = pool_size_2

        self.n_patches_fit = n_patches_fit
        self.batch_size = batch_size
        self.seed = seed

        # Fitted parameters
        self._anchors_1: Optional[np.ndarray] = None
        self._W_half_inv_1: Optional[np.ndarray] = None
        self._anchors_2: Optional[np.ndarray] = None
        self._W_half_inv_2: Optional[np.ndarray] = None

    def _normalize_patches(self, patches: np.ndarray) -> np.ndarray:
        """L2-normalize each patch vector. Prevents scale dominance."""
        norms = np.linalg.norm(patches, axis=-1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        return patches / norms

    def fit(self, X: np.ndarray) -> "CKNFeatureExtractor":
        """Fit the Nyström anchors for both layers on training data.

        Subsamples patches from random images to avoid materializing all patches.

        Args:
            X: Flattened images (N, C*H*W), values in [0, 255] or [0, 1].
        """
        rng = np.random.RandomState(self.seed)
        C, H, W = self.image_shape
        images = X.reshape(-1, C, H, W).astype(np.float64)
        if images.max() > 1.5:
            images = images / 255.0
        N = images.shape[0]

        # --- Layer 1: subsample patches from random images ---
        _, (oh, ow) = _extract_patches_2d(images[:1], self.patch_size_1, self.stride_1)
        n_patches_per_image = oh * ow
        # Pick enough random images to gather n_patches_fit patches
        n_img_needed = min(N, max(200, self.n_patches_fit // n_patches_per_image + 1))
        img_idx = rng.choice(N, n_img_needed, replace=False)
        sample_patches, _ = _extract_patches_2d(
            images[img_idx], self.patch_size_1, self.stride_1
        )
        fit_patches = self._normalize_patches(
            sample_patches.reshape(-1, sample_patches.shape[-1])
        )
        if fit_patches.shape[0] > self.n_patches_fit:
            idx = rng.choice(fit_patches.shape[0], self.n_patches_fit, replace=False)
            fit_patches = fit_patches[idx]

        self._anchors_1, self._W_half_inv_1 = _nystrom_fit(
            fit_patches, self.n_components_1, self.sigma_1, seed=self.seed
        )

        # --- Forward pass through layer 1 (batched) ---
        maps_l1 = self._forward_layer1(images)

        # --- Layer 2: subsample patches from layer 1 maps ---
        _, (oh2, ow2) = _extract_patches_2d(
            maps_l1[:1], self.patch_size_2, self.stride_2
        )
        n_patches_per_image_l2 = oh2 * ow2
        n_img_needed_2 = min(
            N, max(200, self.n_patches_fit // n_patches_per_image_l2 + 1)
        )
        img_idx_2 = rng.choice(N, n_img_needed_2, replace=False)
        sample_patches_2, _ = _extract_patches_2d(
            maps_l1[img_idx_2], self.patch_size_2, self.stride_2
        )
        fit_patches_2 = self._normalize_patches(
            sample_patches_2.reshape(-1, sample_patches_2.shape[-1])
        )
        if fit_patches_2.shape[0] > self.n_patches_fit:
            idx = rng.choice(fit_patches_2.shape[0], self.n_patches_fit, replace=False)
            fit_patches_2 = fit_patches_2[idx]

        self._anchors_2, self._W_half_inv_2 = _nystrom_fit(
            fit_patches_2, self.n_components_2, self.sigma_2, seed=self.seed + 1
        )

        return self

    def _forward_layer1(self, images: np.ndarray) -> np.ndarray:
        """Run layer 1: patches -> Nyström -> reshape -> pool.

        Processes images in mini-batches to limit memory usage.

        Args:
            images: (N, C, H, W)

        Returns:
            Feature maps (N, n_components_1, H1, W1) after pooling.
        """
        N = images.shape[0]
        # Determine spatial dimensions from a single probe
        _, (oh, ow) = _extract_patches_2d(images[:1], self.patch_size_1, self.stride_1)
        pH = oh // self.pool_size_1
        pW = ow // self.pool_size_1
        all_maps = np.empty((N, self.n_components_1, pH, pW))

        # Process in chunks of images to keep patch count manageable
        chunk = max(1, self.batch_size // (oh * ow))
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            patches, _ = _extract_patches_2d(
                images[start:end], self.patch_size_1, self.stride_1
            )
            flat = self._normalize_patches(patches.reshape(-1, patches.shape[-1]))
            projected = _nystrom_transform(
                flat,
                self._anchors_1,
                self._W_half_inv_1,
                self.sigma_1,
                batch_size=self.batch_size,
            )
            n_chunk = end - start
            maps = projected.reshape(n_chunk, oh, ow, self.n_components_1)
            maps = maps.transpose(0, 3, 1, 2)
            all_maps[start:end] = _spatial_pool(maps, self.pool_size_1)

        return all_maps

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Extract CKN features for a set of images.

        Args:
            X: Flattened images (N, C*H*W)

        Returns:
            Feature matrix (N, n_components_2)
        """
        C, H, W = self.image_shape
        images = X.reshape(-1, C, H, W).astype(np.float64)
        if images.max() > 1.5:
            images = images / 255.0

        N = images.shape[0]

        # Layer 1
        maps_l1 = self._forward_layer1(images)

        # Layer 2: patches -> Nyström -> global average pool (batched)
        _, (oh2, ow2) = _extract_patches_2d(
            maps_l1[:1], self.patch_size_2, self.stride_2
        )
        features = np.empty((N, self.n_components_2))

        chunk = max(1, self.batch_size // (oh2 * ow2))
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            patches_l2, _ = _extract_patches_2d(
                maps_l1[start:end], self.patch_size_2, self.stride_2
            )
            flat2 = self._normalize_patches(
                patches_l2.reshape(-1, patches_l2.shape[-1])
            )
            projected2 = _nystrom_transform(
                flat2,
                self._anchors_2,
                self._W_half_inv_2,
                self.sigma_2,
                batch_size=self.batch_size,
            )
            n_chunk = end - start
            maps_l2 = projected2.reshape(n_chunk, oh2, ow2, self.n_components_2)
            features[start:end] = maps_l2.mean(axis=(1, 2))

        # L2 normalize final features
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        features = features / norms

        return features


# Module-level cache for ckn_kernel to avoid redundant refitting across calls.
_ckn_cache: dict = {}


def ckn_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    d: int = 3,
    c: float = 1.0,
    patch_size_1: int = 3,
    stride_1: int = 1,
    n_components_1: int = 256,
    sigma_1: float = 1.2,
    pool_size_1: int = 2,
    patch_size_2: int = 3,
    stride_2: int = 1,
    n_components_2: int = 512,
    sigma_2: float = 1.2,
    pool_size_2: int = 2,
    n_patches_fit: int = 50000,
    batch_size: int = 10000,
    seed: int = 42,
) -> np.ndarray:
    """Polynomial kernel on 2-layer CKN features.

    Always fits the CKN on X2 (the reference / training set). Caches the
    fitted extractor and X2 features so that repeated calls with the same
    X2 (e.g. training Gram then test Gram) avoid redundant computation.

    Args:
        X1: Query images (n1, C*H*W)
        X2: Reference images (n2, C*H*W) — CKN is always fitted on this set
        d: Polynomial degree
        c: Polynomial bias
        (remaining): CKN architecture hyperparameters

    Returns:
        Gram matrix (n1, n2)
    """
    # Cache key: id of the X2 array object
    cache_key = id(X2)

    if cache_key in _ckn_cache:
        extractor, F2 = _ckn_cache[cache_key]
    else:
        extractor = CKNFeatureExtractor(
            patch_size_1=patch_size_1,
            stride_1=stride_1,
            n_components_1=n_components_1,
            sigma_1=sigma_1,
            pool_size_1=pool_size_1,
            patch_size_2=patch_size_2,
            stride_2=stride_2,
            n_components_2=n_components_2,
            sigma_2=sigma_2,
            pool_size_2=pool_size_2,
            n_patches_fit=n_patches_fit,
            batch_size=batch_size,
            seed=seed,
        )
        extractor.fit(X2)
        F2 = extractor.transform(X2)
        _ckn_cache.clear()
        _ckn_cache[cache_key] = (extractor, F2)

    if X1 is X2:
        F1 = F2
    else:
        F1 = extractor.transform(X1)

    return (F1 @ F2.T + c) ** d


# ---------------------------------------------------------------------------
# HOG + CKN Feature Concatenation Kernel
# ---------------------------------------------------------------------------

_hog_ckn_cache: dict = {}


def hog_ckn_concat_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    d: int = 5,
    c: float = 1.0,
    w_hog: float = 0.3,
    # HOG params
    cell_size: int = 4,
    n_bins: int = 9,
    block_size: int = 2,
    # CKN params
    patch_size_1: int = 3,
    stride_1: int = 1,
    n_components_1: int = 256,
    sigma_1: float = 0.6,
    pool_size_1: int = 2,
    patch_size_2: int = 3,
    stride_2: int = 1,
    n_components_2: int = 512,
    sigma_2: float = 0.6,
    pool_size_2: int = 2,
    n_patches_fit: int = 50000,
    batch_size: int = 10000,
    seed: int = 42,
) -> np.ndarray:
    """Polynomial kernel on concatenated [w*HOG_norm, (1-w)*CKN] features.

    Combines per-channel Color HOG descriptors with 2-layer CKN features
    via weighted L2-normalized concatenation, then applies a polynomial kernel.

    CKN is always fitted on X2 (training set). Results are cached.

    Args:
        X1: Query images (n1, C*H*W)
        X2: Reference/training images (n2, C*H*W)
        d: Polynomial degree
        c: Polynomial bias
        w_hog: Weight for HOG features (CKN weight = 1 - w_hog)

    Returns:
        Gram matrix (n1, n2)
    """
    w_ckn = 1.0 - w_hog
    cache_key = id(X2)

    if cache_key in _hog_ckn_cache:
        extractor, F2 = _hog_ckn_cache[cache_key]
    else:
        # Extract and normalize HOG features for X2
        H2 = extract_color_hog_features(
            X2, cell_size=cell_size, n_bins=n_bins, block_size=block_size
        )
        h2_norms = np.linalg.norm(H2, axis=1, keepdims=True)
        h2_norms = np.maximum(h2_norms, 1e-8)
        H2_n = H2 / h2_norms

        # Fit and transform CKN on X2
        extractor = CKNFeatureExtractor(
            patch_size_1=patch_size_1,
            stride_1=stride_1,
            n_components_1=n_components_1,
            sigma_1=sigma_1,
            pool_size_1=pool_size_1,
            patch_size_2=patch_size_2,
            stride_2=stride_2,
            n_components_2=n_components_2,
            sigma_2=sigma_2,
            pool_size_2=pool_size_2,
            n_patches_fit=n_patches_fit,
            batch_size=batch_size,
            seed=seed,
        )
        extractor.fit(X2)
        C2 = extractor.transform(X2)  # already L2-normalized

        F2 = np.hstack([w_hog * H2_n, w_ckn * C2])
        _hog_ckn_cache.clear()
        _hog_ckn_cache[cache_key] = (extractor, F2)

    if X1 is X2:
        F1 = F2
    else:
        H1 = extract_color_hog_features(
            X1, cell_size=cell_size, n_bins=n_bins, block_size=block_size
        )
        h1_norms = np.linalg.norm(H1, axis=1, keepdims=True)
        h1_norms = np.maximum(h1_norms, 1e-8)
        H1_n = H1 / h1_norms
        C1 = extractor.transform(X1)
        F1 = np.hstack([w_hog * H1_n, w_ckn * C1])

    return (F1 @ F2.T + c) ** d
