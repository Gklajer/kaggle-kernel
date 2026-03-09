"""Strict mathematical and structural unit testing for kernel classifiers."""

import numpy as np
import pytest

from kernel_methods.classifiers import KernelRidgeClassifier, KernelSVM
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
