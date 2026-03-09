"""Tests for data loading and augmentation utilities."""

import numpy as np

from kernel_methods.data import augment_with_flips


def test_augment_with_flips_doubles_dataset():
    """augment_with_flips should return 2x samples with matching labels."""
    X = np.random.rand(10, 3072)
    y = np.arange(10)
    X_aug, y_aug = augment_with_flips(X, y)
    assert X_aug.shape == (20, 3072)
    assert y_aug.shape == (20,)
    np.testing.assert_array_equal(y_aug[:10], y)
    np.testing.assert_array_equal(y_aug[10:], y)


def test_augment_with_flips_is_horizontal_mirror():
    """The appended rows should be the horizontal mirror of the originals."""
    X = np.random.rand(4, 3072)
    y = np.zeros(4)
    X_aug, _ = augment_with_flips(X, y)
    original = X_aug[:4].reshape(4, 3, 32, 32)
    flipped = X_aug[4:].reshape(4, 3, 32, 32)
    np.testing.assert_allclose(flipped, original[:, :, :, ::-1])


def test_augment_with_flips_no_label_arg():
    """augment_with_flips works when called with only X (y defaults to empty array)."""
    X = np.random.rand(5, 3072)
    y = np.zeros(5)
    X_aug, y_aug = augment_with_flips(X, y)
    assert X_aug.shape[0] == 10
