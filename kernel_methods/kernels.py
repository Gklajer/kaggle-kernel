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
