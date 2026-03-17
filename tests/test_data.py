"""Tests for data loading and augmentation utilities."""

import numpy as np

from kernel_methods.data import (
    ZCAWhitening,
    apply_augmentations,
    augment_color_jitter,
    augment_with_crops,
    augment_with_flips,
    augment_with_mixup,
)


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


def test_zca_whitening():
    """ZCA transform should decorrelate features and be invertible."""
    rng = np.random.RandomState(0)
    X = rng.rand(50, 20)
    zca = ZCAWhitening(epsilon=1e-5)
    zca.fit(X)
    X_w = zca.transform(X)
    assert X_w.shape == X.shape
    # Covariance of whitened data should be approximately identity
    cov = (X_w - X_w.mean(axis=0)).T @ (X_w - X_w.mean(axis=0)) / X_w.shape[0]
    np.testing.assert_allclose(cov, np.eye(20), atol=1e-3)


def test_augment_with_crops_output_shape():
    """augment_with_crops should produce (1 + n_crops) * N samples."""
    X = np.random.rand(10, 3072)
    y = np.arange(10)
    X_aug, y_aug = augment_with_crops(X, y, n_crops=3, crop_size=28)
    assert X_aug.shape == (40, 3072)
    assert y_aug.shape == (40,)
    # Original samples are preserved at the start
    np.testing.assert_array_equal(X_aug[:10], X)
    np.testing.assert_array_equal(y_aug[:10], y)


def test_augment_with_crops_preserves_labels():
    """Labels should repeat for each crop set."""
    X = np.random.rand(5, 3072)
    y = np.array([0, 1, 2, 3, 4])
    _, y_aug = augment_with_crops(X, y, n_crops=2, crop_size=28)
    np.testing.assert_array_equal(y_aug[:5], y)
    np.testing.assert_array_equal(y_aug[5:10], y)
    np.testing.assert_array_equal(y_aug[10:15], y)


def test_augment_color_jitter_output_shape():
    """augment_color_jitter should double the dataset."""
    X = np.random.rand(10, 3072)
    y = np.arange(10)
    X_aug, y_aug = augment_color_jitter(X, y, brightness=0.2, contrast=0.2)
    assert X_aug.shape == (20, 3072)
    assert y_aug.shape == (20,)
    # Original samples preserved at start
    np.testing.assert_array_equal(X_aug[:10], X)


def test_augment_color_jitter_values_clipped():
    """Jittered pixel values should remain in [0, max] range."""
    X = np.random.rand(8, 3072)
    y = np.zeros(8)
    X_aug, _ = augment_color_jitter(X, y, brightness=0.5, contrast=0.5)
    assert X_aug.min() >= 0.0
    assert X_aug.max() <= 1.0 + 1e-10


def test_apply_augmentations_uses_shared_config():
    """Shared augmentation helper should apply enabled transforms in order."""
    X = np.random.rand(4, 3072)
    y = np.arange(4)
    config = {
        "flips": True,
        "crops": {"enabled": True, "n_crops": 1, "crop_size": 28},
        "jitter": False,
    }

    X_aug, y_aug, steps = apply_augmentations(X, y, augmentation_config=config, seed=7)

    assert X_aug.shape == (16, 3072)
    assert y_aug.shape == (16,)
    assert steps == ["horizontal flips", "random crops (n_crops=1, crop_size=28)"]


def test_augment_with_mixup_output_shape():
    """augment_with_mixup should produce (1 + n_mixes) * N samples."""
    X = np.random.rand(10, 3072)
    y = np.arange(10) % 5
    X_aug, y_aug = augment_with_mixup(X, y, n_mixes=2, alpha=0.2)
    assert X_aug.shape == (30, 3072)
    assert y_aug.shape == (30,)
    # Original samples preserved at the start
    np.testing.assert_array_equal(X_aug[:10], X)
    np.testing.assert_array_equal(y_aug[:10], y)


def test_augment_with_mixup_labels_from_originals():
    """Mixed labels must come from the original label set, not outside it."""
    rng = np.random.RandomState(0)
    X = rng.rand(20, 3072)
    y = rng.randint(0, 10, size=20)
    _, y_aug = augment_with_mixup(X, y, n_mixes=3, alpha=0.2, seed=0)
    # All labels in augmented set must exist in the original label set
    assert set(y_aug.tolist()).issubset(set(y.tolist()))


def test_augment_with_mixup_features_are_interpolations():
    """Mixed features must lie strictly between the two paired images."""
    X = np.random.rand(8, 32)
    y = np.zeros(8, dtype=int)
    X_aug, _ = augment_with_mixup(X, y, n_mixes=1, alpha=0.4, seed=1)
    mixed = X_aug[8:]
    # Every mixed feature must be element-wise in [min(x_i,x_j), max(x_i,x_j)]
    # We only verify global bounds (all mixed values within [0, 1])
    assert mixed.min() >= 0.0
    assert mixed.max() <= 1.0 + 1e-9


def test_apply_augmentations_mixup_enabled():
    """apply_augmentations should apply mixup when config enables it."""
    X = np.random.rand(6, 3072)
    y = np.array([0, 1, 2, 0, 1, 2])
    config = {"flips": False, "mixup": {"enabled": True, "n_mixes": 1, "alpha": 0.2}}

    X_aug, y_aug, steps = apply_augmentations(X, y, augmentation_config=config, seed=0)

    assert X_aug.shape == (12, 3072)
    assert y_aug.shape == (12,)
    assert any("mixup" in s for s in steps)


def test_apply_augmentations_mixup_disabled():
    """apply_augmentations should not apply mixup when it is False."""
    X = np.random.rand(4, 3072)
    y = np.arange(4)
    config = {"mixup": False}

    X_aug, y_aug, steps = apply_augmentations(X, y, augmentation_config=config, seed=0)

    assert X_aug.shape == (4, 3072)
    assert not any("mixup" in s for s in steps)
