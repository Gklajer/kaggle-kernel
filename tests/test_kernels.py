import numpy as np

from kernel_methods.kernels import (
    color_hog_chi2_kernel,
    color_hog_intersection_kernel,
    color_hog_polynomial_kernel,
    extract_color_hog_features,
    extract_hog_features,
    extract_patches,
    hog_chi2_kernel,
    hog_intersection_kernel,
    hog_polynomial_kernel,
    hog_rbf_kernel,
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
