import numpy as np

from kernel_methods.kernels import (
    extract_patches,
    linear_kernel,
    rbf_kernel,
    patch_rbf_kernel,
    patch_matching_rbf_kernel,
    patch_polynomial_kernel,
    patch_matching_kernel,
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
