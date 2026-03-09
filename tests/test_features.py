"""Tests for Fisher Vector pipeline: PCA, GMM, and Fisher encoding."""

import numpy as np
from kernel_methods.features import (
    apply_pca,
    fisher_vector_encode,
    fit_gmm,
    fit_pca,
)


def test_fit_pca_shapes():
    X = np.random.rand(100, 48)
    mean, components = fit_pca(X, n_components=16)
    assert mean.shape == (48,)
    assert components.shape == (16, 48)


def test_fit_pca_clamps_components():
    """PCA components should not exceed min(n_samples, n_features)."""
    X = np.random.rand(10, 5)
    mean, components = fit_pca(X, n_components=100)
    assert components.shape[0] <= 5


def test_apply_pca():
    X = np.random.rand(50, 20)
    mean, components = fit_pca(X, n_components=8)
    projected = apply_pca(X, mean, components)
    assert projected.shape == (50, 8)


def test_fit_gmm_shapes():
    np.random.seed(0)
    X = np.random.rand(200, 16)
    weights, means, variances = fit_gmm(X, n_components=4, max_iter=20)
    assert weights.shape == (4,)
    assert means.shape == (4, 16)
    assert variances.shape == (4, 16)


def test_fit_gmm_weights_sum_to_one():
    np.random.seed(0)
    X = np.random.rand(200, 8)
    weights, _, _ = fit_gmm(X, n_components=4, max_iter=30)
    np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-6)


def test_fit_gmm_variances_positive():
    np.random.seed(0)
    X = np.random.rand(200, 8)
    _, _, variances = fit_gmm(X, n_components=4, max_iter=20)
    assert np.all(variances > 0)


def test_fisher_vector_encode_shape():
    np.random.seed(42)
    K, D = 4, 8
    descriptors = np.random.rand(50, D)
    weights = np.ones(K) / K
    means = np.random.rand(K, D)
    variances = np.ones((K, D)) * 0.5

    fv = fisher_vector_encode(descriptors, weights, means, variances)
    assert fv.shape == (2 * K * D,)


def test_fisher_vector_is_normalized():
    np.random.seed(42)
    K, D = 4, 8
    descriptors = np.random.rand(50, D)
    weights = np.ones(K) / K
    means = np.random.rand(K, D)
    variances = np.ones((K, D)) * 0.5

    fv = fisher_vector_encode(descriptors, weights, means, variances)
    np.testing.assert_allclose(np.linalg.norm(fv), 1.0, atol=1e-6)


def test_fisher_vector_full_pipeline():
    """Integration test: PCA → GMM → Fisher encode produces correct shapes."""
    np.random.seed(0)
    N, n_patches, raw_dim = 20, 25, 48
    patches = np.random.rand(N, n_patches, raw_dim)
    all_patches = patches.reshape(-1, raw_dim)

    mean, components = fit_pca(all_patches, n_components=16)
    proj = apply_pca(all_patches, mean, components)

    K = 4
    weights, means, variances = fit_gmm(proj, n_components=K, max_iter=30)

    fv_dim = 2 * K * 16
    for i in range(N):
        descs = apply_pca(patches[i], mean, components)
        fv = fisher_vector_encode(descs, weights, means, variances)
        assert fv.shape == (fv_dim,)
        assert np.isfinite(fv).all()
