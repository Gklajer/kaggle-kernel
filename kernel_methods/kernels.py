"""Mathematical Kernel Functions mapping inputs to high-dimensional dot-products."""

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
