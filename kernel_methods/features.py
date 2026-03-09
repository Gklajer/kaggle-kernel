"""Dense local descriptor extraction, GMM fitting, and Fisher Vector encoding."""

import numpy as np


def fit_pca(
    descriptors: np.ndarray,
    n_components: int = 64,
) -> tuple:
    """
    Fits PCA on descriptors via truncated SVD.

    Args:
        descriptors: Matrix of shape (n_samples, D)
        n_components: Number of principal components to retain

    Returns:
        (mean, components): mean (D,) and projection matrix (n_components, D)
    """
    mean = descriptors.mean(axis=0)
    centered = descriptors - mean
    n_components = min(n_components, min(centered.shape))
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    return mean, Vt[:n_components]


def apply_pca(
    descriptors: np.ndarray,
    mean: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    """Projects descriptors using pre-fitted PCA parameters."""
    return (descriptors - mean) @ components.T


def _log_responsibilities(
    X: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    """
    Computes unnormalized log-responsibilities for GMM E-step.
    Iterates over components to avoid large (N, K, D) memory allocation.
    """
    N = X.shape[0]
    K, D = means.shape
    log_det = np.sum(np.log(variances), axis=1)
    log_resp = np.empty((N, K))

    for k in range(K):
        diff = X - means[k]
        mahal = np.sum(diff**2 / variances[k], axis=1)
        log_resp[:, k] = -0.5 * (D * np.log(2 * np.pi) + log_det[k] + mahal) + np.log(
            weights[k]
        )

    return log_resp


def fit_gmm(
    X: np.ndarray,
    n_components: int = 64,
    max_iter: int = 100,
    tol: float = 1e-6,
    reg: float = 1e-6,
) -> tuple:
    """
    Fits a diagonal-covariance Gaussian Mixture Model via EM algorithm.

    Args:
        X: Descriptor matrix of shape (n_samples, D)
        n_components: Number of Gaussian components K
        max_iter: Maximum EM iterations
        tol: Convergence tolerance on mean log-likelihood
        reg: Minimum variance floor for numerical stability

    Returns:
        (weights, means, variances): shapes (K,), (K, D), (K, D)
    """
    N, D = X.shape
    K = n_components
    rng = np.random.RandomState(42)

    indices = rng.choice(N, min(K, N), replace=False)
    means = X[indices].copy()
    if K > N:
        extra = rng.randn(K - N, D) * 0.01
        means = np.vstack([means, X.mean(axis=0) + extra])
    variances = np.full((K, D), X.var(axis=0).mean())
    variances = np.maximum(variances, reg)
    weights = np.ones(K) / K

    prev_ll = -np.inf

    for it in range(max_iter):
        log_resp = _log_responsibilities(X, weights, means, variances)

        # Log-likelihood via log-sum-exp
        max_log = log_resp.max(axis=1)
        ll = (max_log + np.log(np.exp(log_resp - max_log[:, None]).sum(axis=1))).mean()

        if it > 0 and abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

        # Normalize responsibilities
        log_resp -= log_resp.max(axis=1, keepdims=True)
        resp = np.exp(log_resp)
        resp /= resp.sum(axis=1, keepdims=True)

        # M-step
        Nk = resp.sum(axis=0)
        Nk = np.maximum(Nk, 1e-10)

        weights = Nk / N
        means = (resp.T @ X) / Nk[:, None]
        variances = (resp.T @ (X**2)) / Nk[:, None] - means**2
        variances = np.maximum(variances, reg)

    return weights, means, variances


def fisher_vector_encode(
    descriptors: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    """
    Computes the Fisher Vector for one image's local descriptors.

    Fully vectorized over K components: no Python loop over components.

    Args:
        descriptors: Local descriptors (T, D) for a single image
        weights: GMM component weights (K,)
        means: GMM component means (K, D)
        variances: GMM diagonal variances (K, D)

    Returns:
        Normalized Fisher Vector of shape (2 * K * D,)
    """
    T = descriptors.shape[0]
    K, D = means.shape

    # Soft assignments: (T, K)
    log_resp = _log_responsibilities(descriptors, weights, means, variances)
    log_resp -= log_resp.max(axis=1, keepdims=True)
    resp = np.exp(log_resp)
    resp /= resp.sum(axis=1, keepdims=True)

    # diff[t, k, d] = descriptors[t, d] - means[k, d]  — shape (T, K, D)
    diff = descriptors[:, None, :] - means[None, :, :]  # (T, K, D)
    std = np.sqrt(variances)  # (K, D)

    # G_mu[k, d] = sum_t resp[t,k] * diff[t,k,d] / std[k,d]  /  (T * sqrt(w_k))
    # weighted_diff: (T, K, D) * resp[:,:,None]
    weighted_diff = resp[:, :, None] * diff  # (T, K, D)
    G_mu = weighted_diff.sum(axis=0) / (std + 1e-10)  # (K, D)
    G_mu /= T * np.sqrt(weights)[:, None] + 1e-10

    # G_sigma[k, d] = sum_t resp[t,k] * (diff^2/var - 1)  /  (T * sqrt(2*w_k))
    G_sigma = (resp[:, :, None] * (diff**2 / (variances + 1e-10) - 1)).sum(axis=0)
    G_sigma /= T * np.sqrt(2 * weights)[:, None] + 1e-10

    fv = np.concatenate([G_mu.ravel(), G_sigma.ravel()])

    # Signed square-root (power) normalization then L2
    fv = np.sign(fv) * np.sqrt(np.abs(fv))
    fv /= np.linalg.norm(fv) + 1e-10

    return fv


def fisher_vector_encode_batch(
    patches_batch: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    """
    Encodes a batch of images as Fisher Vectors simultaneously.
    Much faster than calling fisher_vector_encode per image.

    Args:
        patches_batch: (N, T, D) descriptors for N images
        weights: (K,)
        means: (K, D)
        variances: (K, D)

    Returns:
        (N, 2*K*D) Fisher Vectors
    """
    N, T, D = patches_batch.shape
    K = means.shape[0]

    # Reshape to (N*T, D), compute responsibilities, reshape back
    descs_flat = patches_batch.reshape(N * T, D)
    log_resp = _log_responsibilities(descs_flat, weights, means, variances)
    log_resp -= log_resp.max(axis=1, keepdims=True)
    resp = np.exp(log_resp)
    resp /= resp.sum(axis=1, keepdims=True)
    resp = resp.reshape(N, T, K)  # (N, T, K)

    std = np.sqrt(variances)  # (K, D)
    G_mu = np.zeros((N, K, D))
    G_sigma = np.zeros((N, K, D))

    # Loop over K to avoid (N, T, K, D) memory allocation
    for k in range(K):
        diff_k = patches_batch - means[k]  # (N, T, D)
        r_k = resp[:, :, k : k + 1]  # (N, T, 1)
        G_mu[:, k, :] = (r_k * diff_k / (std[k] + 1e-10)).sum(axis=1) / (
            T * np.sqrt(weights[k]) + 1e-10
        )
        G_sigma[:, k, :] = (r_k * (diff_k**2 / (variances[k] + 1e-10) - 1)).sum(
            axis=1
        ) / (T * np.sqrt(2 * weights[k]) + 1e-10)

    fvs = np.concatenate([G_mu.reshape(N, -1), G_sigma.reshape(N, -1)], axis=1)

    # Per-image power + L2 normalization
    fvs = np.sign(fvs) * np.sqrt(np.abs(fvs))
    norms = np.linalg.norm(fvs, axis=1, keepdims=True) + 1e-10
    fvs /= norms

    return fvs
