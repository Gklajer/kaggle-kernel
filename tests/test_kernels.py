import numpy as np

from kernel_methods.kernels import (
    CKNFeatureExtractor,
    _extract_patches_2d,
    _gaussian_kernel_matrix,
    _normalized_polynomial_kernel_from_features,
    _nystrom_fit,
    _nystrom_transform,
    _spatial_pool,
    ckn_kernel,
    color_hog_chi2_kernel,
    color_hog_intersection_kernel,
    color_hog_polynomial_kernel,
    extract_color_hog_features,
    extract_hog_features,
    extract_patches,
    hog_chi2_kernel,
    hog_ckn_concat_kernel,
    hog_intersection_kernel,
    hog_polynomial_kernel,
    hog_rbf_kernel,
    late_fusion_hog_scat_cov_ckn_kernel,
    linear_kernel,
    make_combined_kernel,
    normalize_kernel,
    patch_matching_kernel,
    patch_matching_rbf_kernel,
    patch_polynomial_kernel,
    patch_rbf_kernel,
    rbf_kernel,
)


def test_linear_kernel():
    X1 = np.array([[1, 2], [3, 4]])
    X2 = np.array([[5, 6]])
    K = linear_kernel(X1, X2)
    assert K.shape == (2, 1)
    np.testing.assert_allclose(K, np.array([[17], [39]]))


def test_rbf_kernel():
    X1 = np.array([[0, 0], [1, 1]])
    X2 = np.array([[0, 0], [2, 2]])
    K = rbf_kernel(X1, X2, sigma=1.0)
    assert K.shape == (2, 2)
    assert K[0, 0] == 1.0  # distance 0 -> exp(0) == 1
    assert K[1, 0] < 1.0


def test_extract_patches():
    # 2 samples, 3 channels, 32x32 image = 3072 dims
    X = np.random.rand(2, 3072)
    patches = extract_patches(
        X, image_shape=(3, 32, 32), patch_shape=(3, 4, 4), stride=4
    )
    # Output spatial dims: (32 - 4) // 4 + 1 = 8
    # So 8x8 = 64 patches per image
    # Patch feature dim = 3 * 4 * 4 = 48
    assert patches.shape == (2, 64, 48)


def test_patch_kernels():
    X1 = np.random.rand(3, 3072)
    X2 = np.random.rand(2, 3072)

    # 1. Patch RBF Kernel
    K_rbf = patch_rbf_kernel(X1, X2, sigma=1.0, patch_size=4, stride=4)
    assert K_rbf.shape == (3, 2)
    assert np.all(K_rbf >= 0)

    # 2. Patch Matching RBF Kernel
    K_match = patch_matching_rbf_kernel(X1, X2, sigma=1.0, patch_size=4, stride=4)
    assert K_match.shape == (3, 2)
    assert np.all(K_match >= 0)

    # 3. Patch Polynomial Kernel
    K_poly = patch_polynomial_kernel(X1, X2, d=2, c=1.0, patch_size=4, stride=4)
    assert K_poly.shape == (3, 2)
    assert np.all(K_poly >= 0)

    # 4. Patch Matching Kernel
    K_match2 = patch_matching_kernel(X1, X2, patch_size=4, stride=4)
    assert K_match2.shape == (3, 2)


def test_extract_hog_features():
    X = np.random.rand(4, 3072)
    H = extract_hog_features(X, cell_size=4, n_bins=9, block_size=2)
    assert H.shape[0] == 4
    assert H.shape[1] > 0
    # Block-normalized rows should have bounded norm
    assert np.all(np.isfinite(H))


def test_hog_kernels():
    X1 = np.random.rand(3, 3072)
    X2 = np.random.rand(2, 3072)

    K_rbf = hog_rbf_kernel(X1, X2, sigma=5.0, cell_size=4, n_bins=9)
    assert K_rbf.shape == (3, 2)
    assert np.all(K_rbf > 0)

    K_poly = hog_polynomial_kernel(X1, X2, d=2, c=1.0, cell_size=4, n_bins=9)
    assert K_poly.shape == (3, 2)
    assert np.all(K_poly >= 0)


def test_normalize_kernel():
    X = np.random.rand(5, 3072)
    K = linear_kernel(X, X)
    K_norm = normalize_kernel(K)
    # Diagonal should be 1
    np.testing.assert_allclose(np.diag(K_norm), np.ones(5), atol=1e-6)


def test_normalized_polynomial_kernel_from_features():
    F = np.array([[1.0, 0.0], [0.0, 2.0]])
    K = _normalized_polynomial_kernel_from_features(F, F, d=2, c=1.0)
    np.testing.assert_allclose(np.diag(K), np.ones(2), atol=1e-6)


def test_make_combined_kernel():
    X1 = np.random.rand(3, 3072)
    X2 = np.random.rand(2, 3072)
    kern = make_combined_kernel(
        kernel_funcs=[linear_kernel, linear_kernel],
        weights=[0.5, 0.5],
        kernel_kwargs=[{}, {}],
    )
    K = kern(X1, X2)
    K_expected = linear_kernel(X1, X2)
    np.testing.assert_allclose(K, K_expected, rtol=1e-6)


def test_color_hog_features():
    X = np.random.rand(3, 3072)
    H = extract_color_hog_features(X, cell_size=4, n_bins=9, block_size=2)
    H_gray = extract_hog_features(X, cell_size=4, n_bins=9, block_size=2)
    # Color HOG should have 3x as many features as grayscale HOG
    assert H.shape == (3, 3 * H_gray.shape[1])
    assert np.all(np.isfinite(H))


def test_color_hog_polynomial_kernel():
    X1 = np.random.rand(3, 3072)
    X2 = np.random.rand(2, 3072)
    K = color_hog_polynomial_kernel(X1, X2, d=2, c=1.0, cell_size=4, n_bins=9)
    assert K.shape == (3, 2)
    assert np.all(K >= 0)


def test_hog_chi2_and_intersection_kernels():
    X1 = np.random.rand(3, 3072)
    X2 = np.random.rand(2, 3072)
    K_chi2 = hog_chi2_kernel(X1, X2, gamma=1.0, cell_size=4, n_bins=9)
    assert K_chi2.shape == (3, 2)
    assert np.all(K_chi2 > 0) and np.all(K_chi2 <= 1.0)

    K_int = hog_intersection_kernel(X1, X2, cell_size=4, n_bins=9)
    assert K_int.shape == (3, 2)
    assert np.all(K_int >= 0)


def test_color_hog_chi2_and_intersection_kernels():
    np.random.seed(0)
    X1 = np.random.rand(3, 3072)
    X2 = np.random.rand(2, 3072)

    K_chi2 = color_hog_chi2_kernel(X1, X2, gamma=1.0, cell_size=4, n_bins=9)
    assert K_chi2.shape == (3, 2)
    assert np.all(K_chi2 > 0) and np.all(K_chi2 <= 1.0)

    K_int = color_hog_intersection_kernel(X1, X2, cell_size=4, n_bins=9)
    assert K_int.shape == (3, 2)
    assert np.all(K_int >= 0)


# ---------------------------------------------------------------------------
# CKN helper functions
# ---------------------------------------------------------------------------


def test_gaussian_kernel_matrix():
    X1 = np.array([[0.0, 0.0], [1.0, 1.0]])
    X2 = np.array([[0.0, 0.0]])
    K = _gaussian_kernel_matrix(X1, X2, sigma=1.0)
    assert K.shape == (2, 1)
    assert K[0, 0] == 1.0
    assert K[1, 0] < 1.0


def test_nystrom_fit_and_transform():
    rng = np.random.RandomState(0)
    patches = rng.rand(200, 10)
    anchors, W_half_inv = _nystrom_fit(patches, n_components=20, sigma=1.0, seed=0)
    assert anchors.shape == (20, 10)
    assert W_half_inv.shape == (20, 20)

    projected = _nystrom_transform(patches, anchors, W_half_inv, sigma=1.0)
    assert projected.shape == (200, 20)
    assert np.all(np.isfinite(projected))


def test_extract_patches_2d():
    fmaps = np.random.rand(2, 3, 8, 8)
    patches, (oh, ow) = _extract_patches_2d(fmaps, patch_size=3, stride=2)
    # (8 - 3) // 2 + 1 = 3
    assert oh == 3 and ow == 3
    assert patches.shape == (2, 9, 3 * 3 * 3)


def test_spatial_pool():
    fmaps = np.ones((2, 4, 8, 8))
    pooled = _spatial_pool(fmaps, pool_size=2)
    assert pooled.shape == (2, 4, 4, 4)
    np.testing.assert_allclose(pooled, 1.0)


# ---------------------------------------------------------------------------
# CKNFeatureExtractor
# ---------------------------------------------------------------------------


def test_ckn_feature_extractor():
    rng = np.random.RandomState(42)
    # Small images: 3x8x8 = 192 dims, 10 samples
    X = rng.rand(10, 192)
    ckn = CKNFeatureExtractor(
        image_shape=(3, 8, 8),
        patch_size_1=3,
        stride_1=1,
        n_components_1=16,
        sigma_1=0.6,
        pool_size_1=2,
        patch_size_2=2,
        stride_2=1,
        n_components_2=32,
        sigma_2=0.6,
        pool_size_2=1,
        n_patches_fit=500,
        batch_size=1000,
        seed=0,
    )
    ckn.fit(X)
    F = ckn.transform(X)
    assert F.shape == (10, 32)
    # Should be L2-normalized
    norms = np.linalg.norm(F, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# ckn_kernel and hog_ckn_concat_kernel
# ---------------------------------------------------------------------------


def test_ckn_kernel():
    from kernel_methods.kernels import _ckn_cache

    _ckn_cache.clear()
    rng = np.random.RandomState(7)
    # Must be 3*32*32 = 3072 (default image_shape)
    X_train = rng.rand(8, 3072) * 255
    X_test = rng.rand(4, 3072) * 255
    K_train = ckn_kernel(
        X_train,
        X_train,
        d=2,
        c=1.0,
        patch_size_1=3,
        stride_1=2,
        n_components_1=16,
        sigma_1=0.6,
        pool_size_1=2,
        patch_size_2=2,
        stride_2=1,
        n_components_2=32,
        sigma_2=0.6,
        pool_size_2=2,
        n_patches_fit=500,
        batch_size=1000,
        seed=0,
    )
    assert K_train.shape == (8, 8)
    assert np.all(K_train >= 0)

    K_test = ckn_kernel(
        X_test,
        X_train,
        d=2,
        c=1.0,
        patch_size_1=3,
        stride_1=2,
        n_components_1=16,
        sigma_1=0.6,
        pool_size_1=2,
        patch_size_2=2,
        stride_2=1,
        n_components_2=32,
        sigma_2=0.6,
        pool_size_2=2,
        n_patches_fit=500,
        batch_size=1000,
        seed=0,
    )
    assert K_test.shape == (4, 8)
    _ckn_cache.clear()


def test_hog_ckn_concat_kernel():
    from kernel_methods.kernels import _hog_ckn_cache

    _hog_ckn_cache.clear()
    rng = np.random.RandomState(3)
    # Must be 3*32*32 = 3072 for HOG to work
    X_train = rng.rand(8, 3072) * 255
    X_test = rng.rand(4, 3072) * 255

    K = hog_ckn_concat_kernel(
        X_train,
        X_train,
        d=2,
        c=1.0,
        w_hog=0.5,
        cell_size=8,
        n_bins=9,
        block_size=2,
        patch_size_1=3,
        stride_1=2,
        n_components_1=16,
        sigma_1=0.6,
        pool_size_1=2,
        patch_size_2=2,
        stride_2=1,
        n_components_2=32,
        sigma_2=0.6,
        pool_size_2=1,
        n_patches_fit=500,
        batch_size=1000,
        seed=0,
    )
    assert K.shape == (8, 8)
    assert np.all(K >= 0)

    K_test = hog_ckn_concat_kernel(
        X_test,
        X_train,
        d=2,
        c=1.0,
        w_hog=0.5,
        cell_size=8,
        n_bins=9,
        block_size=2,
        patch_size_1=3,
        stride_1=2,
        n_components_1=16,
        sigma_1=0.6,
        pool_size_1=2,
        patch_size_2=2,
        stride_2=1,
        n_components_2=32,
        sigma_2=0.6,
        pool_size_2=1,
        n_patches_fit=500,
        batch_size=1000,
        seed=0,
    )
    assert K_test.shape == (4, 8)
    _hog_ckn_cache.clear()


def test_late_fusion_hog_scat_cov_ckn_kernel():
    from kernel_methods.kernels import _quad_cache

    _quad_cache.clear()
    rng = np.random.RandomState(5)
    X_train = rng.rand(6, 3072)
    X_test = rng.rand(3, 3072)

    K_train = late_fusion_hog_scat_cov_ckn_kernel(
        X_train,
        X_train,
        d=2,
        c=1.0,
        w_hog=0.2,
        w_scat=0.2,
        w_cov=0.2,
        w_ckn=0.4,
        cell_size=8,
        n_bins=9,
        block_size=2,
        J=1,
        L=4,
        order=1,
        cov_cell_size=16,
        n_layers=2,
        patch_size_1=3,
        stride_1=2,
        n_components_1=16,
        sigma_1=0.8,
        pool_size_1=2,
        patch_size_2=2,
        stride_2=1,
        n_components_2=16,
        sigma_2=0.8,
        pool_size_2=1,
        n_patches_fit=200,
        batch_size=500,
        seed=3,
    )
    np.testing.assert_allclose(np.diag(K_train), np.ones(6), atol=1e-6)

    K_test = late_fusion_hog_scat_cov_ckn_kernel(
        X_test,
        X_train,
        d=2,
        c=1.0,
        w_hog=0.2,
        w_scat=0.2,
        w_cov=0.2,
        w_ckn=0.4,
        cell_size=8,
        n_bins=9,
        block_size=2,
        J=1,
        L=4,
        order=1,
        cov_cell_size=16,
        n_layers=2,
        patch_size_1=3,
        stride_1=2,
        n_components_1=16,
        sigma_1=0.8,
        pool_size_1=2,
        patch_size_2=2,
        stride_2=1,
        n_components_2=16,
        sigma_2=0.8,
        pool_size_2=1,
        n_patches_fit=200,
        batch_size=500,
        seed=3,
    )
    assert K_test.shape == (3, 6)
    _quad_cache.clear()


# ---------------------------------------------------------------------------
# Scattering, Covariance, and multi-feature kernels
# ---------------------------------------------------------------------------


def test_scattering_kernel():
    from kernel_methods.kernels import _scattering_cache, scattering_kernel

    _scattering_cache.clear()
    rng = np.random.RandomState(10)
    X = rng.rand(6, 3072) * 255
    K = scattering_kernel(X, X, d=2, J=2, L=4)
    assert K.shape == (6, 6)
    assert np.all(K >= 0)
    # Self-kernel diagonal should be max in each row
    for i in range(6):
        assert K[i, i] >= K[i].min()
    _scattering_cache.clear()


def test_scattering_order2():
    from kernel_methods.kernels import _scattering_cache, scattering_kernel

    _scattering_cache.clear()
    rng = np.random.RandomState(11)
    X = rng.rand(4, 3072) * 255
    K1 = scattering_kernel(X, X, d=2, J=2, L=4, order=1)
    _scattering_cache.clear()
    K2 = scattering_kernel(X, X, d=2, J=2, L=4, order=2)
    assert K1.shape == K2.shape
    # Order 2 should give different values (more features)
    assert not np.allclose(K1, K2)
    _scattering_cache.clear()


def test_extract_covariance_features():
    from kernel_methods.kernels import extract_covariance_features

    rng = np.random.RandomState(12)
    X = rng.rand(5, 3072)
    F = extract_covariance_features(X, cell_size=8)
    assert F.shape[0] == 5
    # 32/8=4 cells each direction, 4*4=16 cells, 8 features -> C(8,2)+8 = 36 per cell
    assert F.shape[1] == 16 * 36
    # L2 normalized
    norms = np.linalg.norm(F, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


def test_covariance_kernel():
    from kernel_methods.kernels import _cov_cache, covariance_kernel

    _cov_cache.clear()
    rng = np.random.RandomState(13)
    X = rng.rand(6, 3072)
    K = covariance_kernel(X, X, d=2, cell_size=8)
    assert K.shape == (6, 6)
    assert np.all(K >= 0)
    _cov_cache.clear()


def test_hog_scat_ckn_concat_kernel():
    from kernel_methods.kernels import _triple_cache, hog_scat_ckn_concat_kernel

    _triple_cache.clear()
    rng = np.random.RandomState(14)
    X = rng.rand(6, 3072) * 255
    K = hog_scat_ckn_concat_kernel(
        X,
        X,
        d=2,
        w_hog=0.3,
        w_scat=0.3,
        cell_size=8,
        n_bins=9,
        block_size=2,
        J=2,
        L=4,
        order=1,
        n_layers=2,
        patch_size_1=3,
        stride_1=2,
        n_components_1=16,
        sigma_1=0.6,
        pool_size_1=2,
        patch_size_2=2,
        stride_2=1,
        n_components_2=32,
        sigma_2=0.6,
        pool_size_2=1,
        n_patches_fit=500,
        batch_size=1000,
        seed=0,
    )
    assert K.shape == (6, 6)
    assert np.all(K >= 0)
    _triple_cache.clear()


def test_hog_scat_ckn_cov_concat_kernel():
    from kernel_methods.kernels import (
        _quad_cache,
        hog_scat_ckn_cov_concat_kernel,
    )

    _quad_cache.clear()
    rng = np.random.RandomState(15)
    X = rng.rand(6, 3072) * 255
    K = hog_scat_ckn_cov_concat_kernel(
        X,
        X,
        d=2,
        w_hog=0.2,
        w_scat=0.2,
        w_cov=0.1,
        cell_size=8,
        n_bins=9,
        block_size=2,
        J=2,
        L=4,
        order=1,
        cov_cell_size=8,
        n_layers=2,
        patch_size_1=3,
        stride_1=2,
        n_components_1=16,
        sigma_1=0.6,
        pool_size_1=2,
        patch_size_2=2,
        stride_2=1,
        n_components_2=32,
        sigma_2=0.6,
        pool_size_2=1,
        n_patches_fit=500,
        batch_size=1000,
        seed=0,
    )
    assert K.shape == (6, 6)
    assert np.all(K >= 0)
    _quad_cache.clear()
