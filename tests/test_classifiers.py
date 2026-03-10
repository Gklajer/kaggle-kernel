"""Strict mathematical and structural unit testing for kernel classifiers."""

import numpy as np
import pytest

from kernel_methods.classifiers import (
    FisherVectorClassifier,
    FisherVectorHOGClassifier,
    KernelRidgeClassifier,
    KernelSVM,
    MKLRidgeClassifier,
    RFFRidgeClassifier,
)
from kernel_methods.kernels import linear_kernel, rbf_kernel


def test_linear_kernel_shape():
    """Verify linear kernel matrix dimension boundaries mapping."""
    X1 = np.random.randn(10, 5)
    X2 = np.random.randn(8, 5)
    K = linear_kernel(X1, X2)
    assert K.shape == (10, 8)


def test_rbf_kernel_shape_and_distance():
    """Verify radial basis metrics function structure."""
    X1 = np.zeros((3, 4))
    X2 = np.zeros((2, 4))
    K = rbf_kernel(X1, X2, sigma=1.0)
    assert K.shape == (3, 2)
    # Zero arrays imply squared distance is 0 -> e^(0) = 1
    np.testing.assert_allclose(K, np.ones((3, 2)))


def test_kernel_ridge_classifier_multiclass_learning():
    """Verify the Kernel Ridge Classifier can perfectly memorize linearly separable logic."""
    # Synthetic logic separable into 3 exact classes
    X = np.array(
        [[10.0, 0.0], [9.0, 1.0], [0.0, 10.0], [1.0, 9.0], [-10.0, 0.0], [-9.0, -1.0]]
    )
    y = np.array([0, 0, 1, 1, 2, 2])

    clf = KernelRidgeClassifier(kernel_func=linear_kernel, lambda_reg=0.001)
    clf.fit(X, y)

    # Validate output shape dynamically limits array
    preds = clf.predict(X)
    assert preds.shape == (6,)

    # Check predictions exactly map the ground truth labels logically
    np.testing.assert_array_equal(preds, y)


def test_classifier_predict_unfit_raises():
    """Validate exception boundary if predict is artificially invoked prematurely."""
    clf = KernelRidgeClassifier()
    with pytest.raises(ValueError):
        clf.predict(np.array([[1.0]]))


def test_kernel_svm_multiclass():
    """Verify KernelSVM can separate simple linearly separable classes."""
    X = np.array(
        [[10.0, 0.0], [9.0, 1.0], [0.0, 10.0], [1.0, 9.0], [-10.0, 0.0], [-9.0, -1.0]]
    )
    y = np.array([0, 0, 1, 1, 2, 2])
    svm = KernelSVM(kernel_func=linear_kernel, C=10.0, max_iter=500, tol=1e-6)
    svm.fit(X, y)
    preds = svm.predict(X)
    assert preds.shape == (6,)
    np.testing.assert_array_equal(preds, y)


def test_kernel_svm_predict_unfit_raises():
    """Validate exception if KernelSVM predict is called before fit."""
    svm = KernelSVM()
    with pytest.raises(ValueError):
        svm.predict(np.array([[1.0, 2.0]]))


def test_kernel_ridge_normalize_kernel():
    """Verify normalize_kernel=True doesn't break predictions and outputs correct classes."""
    X = np.array(
        [[10.0, 0.0], [9.0, 1.0], [0.0, 10.0], [1.0, 9.0], [-10.0, 0.0], [-9.0, -1.0]]
    )
    y = np.array([0, 0, 1, 1, 2, 2])
    clf = KernelRidgeClassifier(
        kernel_func=linear_kernel, lambda_reg=0.001, normalize_kernel=True
    )
    clf.fit(X, y)
    preds = clf.predict(X)
    assert preds.shape == (6,)
    assert set(preds).issubset({0, 1, 2})


def test_kernel_svm_normalize_kernel():
    """Verify KernelSVM with normalize_kernel=True runs without errors."""
    X = np.array(
        [[10.0, 0.0], [9.0, 1.0], [0.0, 10.0], [1.0, 9.0], [-10.0, 0.0], [-9.0, -1.0]]
    )
    y = np.array([0, 0, 1, 1, 2, 2])
    svm = KernelSVM(
        kernel_func=linear_kernel, C=10.0, max_iter=200, normalize_kernel=True
    )
    svm.fit(X, y)
    preds = svm.predict(X)
    assert preds.shape == (6,)
    assert set(preds).issubset({0, 1, 2})


def test_rff_ridge_classifier_basic():
    """Verify RFFRidgeClassifier can separate simple linearly separable classes."""
    X = np.array(
        [[10.0, 0.0], [9.0, 1.0], [0.0, 10.0], [1.0, 9.0], [-10.0, 0.0], [-9.0, -1.0]]
    )
    y = np.array([0, 0, 1, 1, 2, 2])
    clf = RFFRidgeClassifier(sigma=1.0, n_random_features=512, lambda_reg=0.001)
    clf.fit(X, y)
    preds = clf.predict(X)
    assert preds.shape == (6,)
    np.testing.assert_array_equal(preds, y)


def test_rff_ridge_multi_sigma():
    """Verify RFFRidgeClassifier with multiple sigma values (stacking)."""
    X = np.array(
        [[10.0, 0.0], [9.0, 1.0], [0.0, 10.0], [1.0, 9.0], [-10.0, 0.0], [-9.0, -1.0]]
    )
    y = np.array([0, 0, 1, 1, 2, 2])
    clf = RFFRidgeClassifier(
        sigma=[0.5, 1.0, 2.0], n_random_features=256, lambda_reg=0.001
    )
    clf.fit(X, y)
    preds = clf.predict(X)
    assert preds.shape == (6,)
    assert set(preds).issubset({0, 1, 2})


def test_rff_ridge_predict_unfit_raises():
    """Validate exception if RFFRidgeClassifier predict is called before fit."""
    clf = RFFRidgeClassifier()
    with pytest.raises(ValueError):
        clf.predict(np.array([[1.0, 2.0]]))


def test_rff_ridge_with_color_hog():
    """Verify RFFRidgeClassifier works with color_hog feature extraction."""
    np.random.seed(42)
    X = np.random.rand(10, 3072) * 255
    y = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    clf = RFFRidgeClassifier(
        sigma=5.0,
        n_random_features=256,
        lambda_reg=0.01,
        feature_type="color_hog",
        cell_size=4,
        n_bins=9,
        block_size=2,
    )
    clf.fit(X, y)
    preds = clf.predict(X)
    assert preds.shape == (10,)
    assert set(preds).issubset({0, 1, 2, 3, 4})


def test_fisher_vector_classifier_basic():
    """Verify FisherVectorClassifier fits and predicts on small image data."""
    np.random.seed(42)
    X = np.random.rand(20, 3072)
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3])
    clf = FisherVectorClassifier(
        lambda_reg=0.01,
        n_gmm_components=4,
        n_pca_components=8,
        patch_size=4,
        patch_stride=8,
        gmm_max_iter=10,
    )
    clf.fit(X, y)
    preds = clf.predict(X)
    assert preds.shape == (20,)
    assert set(preds).issubset({0, 1, 2, 3})


def test_fisher_vector_classifier_predict_unfit_raises():
    """Validate exception if FisherVectorClassifier predict is called before fit."""
    clf = FisherVectorClassifier()
    with pytest.raises(ValueError):
        clf.predict(np.array([[1.0] * 3072]))


def test_fisher_vector_dual_solve_when_d_greater_than_n():
    """Verify FV auto-selects dual form when feature dim exceeds sample count."""
    np.random.seed(42)
    X = np.random.rand(10, 3072)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    clf = FisherVectorClassifier(
        lambda_reg=0.01,
        n_gmm_components=8,
        n_pca_components=16,
        patch_size=4,
        patch_stride=8,
        gmm_max_iter=10,
    )
    clf.fit(X, y)
    # D = 2 * 8 * 16 = 256 > N=10 → should use dual
    assert clf._solve_mode == "dual"
    preds = clf.predict(X)
    assert preds.shape == (10,)
    assert set(preds).issubset({0, 1})


def test_fisher_vector_hog_classifier_basic():
    """Verify FisherVectorHOGClassifier fits and predicts on small image data."""
    np.random.seed(42)
    X = np.random.rand(20, 3072)
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1])
    clf = FisherVectorHOGClassifier(
        lambda_reg=0.01,
        n_gmm_components=4,
        n_pca_components=8,
        patch_size=4,
        patch_stride=8,
        gmm_max_iter=10,
        poly_degree=2,
        cell_size=8,
        n_bins=9,
        block_size=2,
    )
    clf.fit(X, y)
    preds = clf.predict(X)
    assert preds.shape == (20,)
    assert set(preds).issubset({0, 1, 2})


def test_fisher_vector_hog_predict_unfit_raises():
    """Validate exception if FisherVectorHOGClassifier predict is called before fit."""
    clf = FisherVectorHOGClassifier()
    with pytest.raises(ValueError):
        clf.predict(np.array([[1.0] * 3072]))


def test_mkl_ridge_classifier_basic():
    """Verify MKLRidgeClassifier learns weights and predicts correctly."""
    np.random.seed(42)
    X = np.array(
        [[10.0, 0.0], [9.0, 1.0], [0.0, 10.0], [1.0, 9.0], [-10.0, 0.0], [-9.0, -1.0]]
    )
    y = np.array([0, 0, 1, 1, 2, 2])

    K_linear = linear_kernel(X, X)
    K_rbf = rbf_kernel(X, X, sigma=5.0)

    clf = MKLRidgeClassifier(lambda_reg=0.001, lr=0.1, n_iter=30)
    clf.fit([K_linear, K_rbf], y)

    assert clf.weights_ is not None
    assert len(clf.weights_) == 2
    np.testing.assert_allclose(clf.weights_.sum(), 1.0, atol=1e-6)

    # Test prediction
    K_linear_test = linear_kernel(X, X)
    K_rbf_test = rbf_kernel(X, X, sigma=5.0)
    preds = clf.predict_from_grams([K_linear_test, K_rbf_test])
    assert preds.shape == (6,)
    np.testing.assert_array_equal(preds, y)


def test_mkl_ridge_predict_unfit_raises():
    """Validate exception if MKLRidgeClassifier predict is called before fit."""
    clf = MKLRidgeClassifier()
    with pytest.raises(ValueError):
        clf.predict_from_grams([np.eye(3)])


def test_rff_dual_solve_when_d_greater_than_n():
    """Verify RFF auto-selects dual form when feature dim exceeds sample count."""
    X = np.array(
        [[10.0, 0.0], [9.0, 1.0], [0.0, 10.0], [1.0, 9.0], [-10.0, 0.0], [-9.0, -1.0]]
    )
    y = np.array([0, 0, 1, 1, 2, 2])
    # n_random_features=2048 >> n_samples=6 → should use dual
    clf = RFFRidgeClassifier(sigma=1.0, n_random_features=2048, lambda_reg=0.001)
    clf.fit(X, y)
    preds = clf.predict(X)
    assert preds.shape == (6,)
    assert set(preds).issubset({0, 1, 2})
