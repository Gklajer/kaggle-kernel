import os

import numpy as np
import pandas as pd
import scipy.linalg


def load_features(path: str) -> np.ndarray:
    """Loads feature matrix from a CSV file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    return np.array(pd.read_csv(path, header=None, sep=",", usecols=range(3072)))


def load_labels(path: str) -> np.ndarray:
    """Loads integer labels from a CSV file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    return np.array(pd.read_csv(path, sep=",", usecols=[1])).squeeze()


def augment_with_flips(
    X: np.ndarray, y: np.ndarray, image_shape: tuple = (3, 32, 32)
) -> tuple:
    """
    Doubles the dataset by appending horizontally flipped copies of each image.
    For CIFAR-style images stored as flat (C, H, W) vectors, flipping reverses
    the width axis, which is a label-preserving augmentation.

    Args:
        X: Feature matrix of shape (n_samples, C*H*W)
        y: Label array of shape (n_samples,)
        image_shape: Tuple (C, H, W) describing the image layout

    Returns:
        (X_aug, y_aug): augmented arrays with 2*n_samples rows
    """
    C, H, W = image_shape
    images = X.reshape(-1, C, H, W)
    flipped = images[:, :, :, ::-1].reshape(X.shape[0], -1)
    return np.concatenate([X, flipped], axis=0), np.concatenate([y, y], axis=0)


def augment_with_crops(
    X: np.ndarray,
    y: np.ndarray,
    n_crops: int = 5,
    crop_size: int = 28,
    image_shape: tuple = (3, 32, 32),
    seed: int = 42,
) -> tuple:
    """Augments the dataset with random crops resized back to original size.

    For each image, generates ``n_crops`` random crops of ``crop_size x crop_size``
    then pads them back to the original H×W with zero-padding (centred).

    Args:
        X: Feature matrix (n_samples, C*H*W)
        y: Labels (n_samples,)
        n_crops: Number of random crops per image
        crop_size: Side length of the random crop
        image_shape: (C, H, W) layout
        seed: Random seed

    Returns:
        (X_aug, y_aug): augmented arrays with (1 + n_crops)*n_samples rows
    """
    C, H, W = image_shape
    rng = np.random.RandomState(seed)
    images = X.reshape(-1, C, H, W)
    N = images.shape[0]

    max_y = H - crop_size
    max_x = W - crop_size

    all_augmented = [X]
    all_labels = [y]

    for _ in range(n_crops):
        top = rng.randint(0, max_y + 1, size=N)
        left = rng.randint(0, max_x + 1, size=N)
        padded = np.zeros_like(images)
        pad_y = (H - crop_size) // 2
        pad_x = (W - crop_size) // 2
        for i in range(N):
            crop = images[
                i, :, top[i] : top[i] + crop_size, left[i] : left[i] + crop_size
            ]
            padded[i, :, pad_y : pad_y + crop_size, pad_x : pad_x + crop_size] = crop
        all_augmented.append(padded.reshape(N, -1))
        all_labels.append(y)

    return np.concatenate(all_augmented, axis=0), np.concatenate(all_labels, axis=0)


def augment_color_jitter(
    X: np.ndarray,
    y: np.ndarray,
    brightness: float = 0.2,
    contrast: float = 0.2,
    image_shape: tuple = (3, 32, 32),
    seed: int = 42,
) -> tuple:
    """Augments the dataset with random brightness and contrast perturbations.

    Args:
        X: Feature matrix (n_samples, C*H*W), values assumed [0, 1] or [0, 255]
        y: Labels (n_samples,)
        brightness: Maximum brightness shift (fraction of range)
        contrast: Maximum contrast scaling deviation from 1.0
        image_shape: (C, H, W) layout
        seed: Random seed

    Returns:
        (X_aug, y_aug): augmented (original + jittered) with 2*n_samples rows
    """
    rng = np.random.RandomState(seed)
    C, H, W = image_shape
    N = X.shape[0]
    images = X.reshape(N, C, H, W).astype(np.float64)

    is_byte = images.max() > 1.5
    vmax = 255.0 if is_byte else 1.0

    # Per-image random brightness shift and contrast scale
    b_shift = rng.uniform(-brightness, brightness, size=(N, 1, 1, 1)) * vmax
    c_scale = rng.uniform(1.0 - contrast, 1.0 + contrast, size=(N, 1, 1, 1))

    # Per-image channel mean for contrast adjustment
    means = images.mean(axis=(2, 3), keepdims=True)
    jittered = c_scale * (images - means) + means + b_shift
    jittered = np.clip(jittered, 0.0, vmax).reshape(N, -1)

    return (
        np.concatenate([X, jittered], axis=0),
        np.concatenate([y, y], axis=0),
    )


def augment_with_mixup(
    X: np.ndarray,
    y: np.ndarray,
    n_mixes: int = 1,
    alpha: float = 0.2,
    seed: int = 42,
) -> tuple:
    """Augments the dataset with Mixup virtual samples.

    For each original image, generates ``n_mixes`` virtual images by linearly
    interpolating between it and a random partner image drawn from the same
    dataset.  Mixing weights λ are sampled from Beta(alpha, alpha):

        x_mix = λ * x_i + (1 - λ) * x_j
        y_mix = y_i  if λ >= 0.5  else  y_j   (hard-label assignment)

    Hard-label assignment is chosen because the downstream kernel classifiers
    use one-hot / multi-class encodings rather than soft targets.

    Args:
        X: Feature matrix (n_samples, n_features)
        y: Integer label array (n_samples,)
        n_mixes: Number of mixed virtual samples generated per original image
        alpha: Beta distribution concentration parameter.  Smaller values
            (e.g. 0.1–0.2) produce weights close to 0 or 1, keeping virtual
            samples near the originals.  Larger values (0.4–1.0) produce
            more evenly blended mixtures.
        seed: Random seed for reproducibility

    Returns:
        (X_aug, y_aug): concatenated original + virtual samples with
            (1 + n_mixes) * n_samples rows
    """
    rng = np.random.RandomState(seed)
    N = X.shape[0]

    all_X = [X]
    all_y = [y]

    for _ in range(n_mixes):
        lam = rng.beta(alpha, alpha, size=N)
        partner_idx = rng.randint(0, N, size=N)
        mixed_X = lam[:, None] * X + (1.0 - lam[:, None]) * X[partner_idx]
        mixed_y = np.where(lam >= 0.5, y, y[partner_idx])
        all_X.append(mixed_X)
        all_y.append(mixed_y)

    return np.concatenate(all_X, axis=0), np.concatenate(all_y, axis=0)


def apply_augmentations(
    X: np.ndarray,
    y: np.ndarray,
    augmentation_config: dict | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Apply a shared augmentation policy used by evaluation and submission.

    Supported config structure:
        {
            "flips": bool,
            "crops": bool | {"enabled": bool, "n_crops": int, "crop_size": int},
            "jitter": bool | {"enabled": bool, "brightness": float, "contrast": float},
            "mixup": bool | {"enabled": bool, "n_mixes": int, "alpha": float},
        }
    """
    config = dict(augmentation_config or {})
    steps: list[str] = []

    if config.get("flips", False):
        X, y = augment_with_flips(X, y)
        steps.append("horizontal flips")

    crops = config.get("crops", False)
    if isinstance(crops, dict):
        crop_enabled = crops.get("enabled", True)
        crop_kwargs = {
            "n_crops": crops.get("n_crops", 3),
            "crop_size": crops.get("crop_size", 28),
            "image_shape": crops.get("image_shape", (3, 32, 32)),
            "seed": crops.get("seed", seed),
        }
    else:
        crop_enabled = bool(crops)
        crop_kwargs = {"n_crops": 3, "crop_size": 28, "seed": seed}

    if crop_enabled:
        X, y = augment_with_crops(X, y, **crop_kwargs)
        steps.append(
            f"random crops (n_crops={crop_kwargs['n_crops']}, crop_size={crop_kwargs['crop_size']})"
        )

    jitter = config.get("jitter", False)
    if isinstance(jitter, dict):
        jitter_enabled = jitter.get("enabled", True)
        jitter_kwargs = {
            "brightness": jitter.get("brightness", 0.15),
            "contrast": jitter.get("contrast", 0.15),
            "image_shape": jitter.get("image_shape", (3, 32, 32)),
            "seed": jitter.get("seed", seed),
        }
    else:
        jitter_enabled = bool(jitter)
        jitter_kwargs = {"brightness": 0.15, "contrast": 0.15, "seed": seed}

    if jitter_enabled:
        X, y = augment_color_jitter(X, y, **jitter_kwargs)
        steps.append(
            "color jitter "
            f"(brightness={jitter_kwargs['brightness']}, contrast={jitter_kwargs['contrast']})"
        )

    mixup = config.get("mixup", False)
    if isinstance(mixup, dict):
        mixup_enabled = mixup.get("enabled", True)
        mixup_kwargs = {
            "n_mixes": mixup.get("n_mixes", 1),
            "alpha": mixup.get("alpha", 0.2),
            "seed": mixup.get("seed", seed),
        }
    else:
        mixup_enabled = bool(mixup)
        mixup_kwargs = {"n_mixes": 1, "alpha": 0.2, "seed": seed}

    if mixup_enabled:
        X, y = augment_with_mixup(X, y, **mixup_kwargs)
        steps.append(
            f"mixup (n_mixes={mixup_kwargs['n_mixes']}, alpha={mixup_kwargs['alpha']})"
        )

    return X, y, steps


class ZCAWhitening:
    """ZCA (Zero-phase Component Analysis) whitening transform.

    Decorrelates pixel features by projecting onto whitened PCA axes
    rotated back into pixel space, preserving spatial structure.
    Dramatically improves kernel methods on raw image data.
    """

    def __init__(self, epsilon: float = 1e-5):
        self.epsilon = epsilon
        self._mean: np.ndarray | None = None
        self._W: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ZCAWhitening":
        """Compute ZCA whitening matrix from training data."""
        self._mean = X.mean(axis=0)
        X_c = X - self._mean
        cov = (X_c.T @ X_c) / X_c.shape[0]
        eigvals, eigvecs = scipy.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0)
        # W_zca = V * diag(1/sqrt(lambda + eps)) * V^T
        scale = 1.0 / np.sqrt(eigvals + self.epsilon)
        self._W = (eigvecs * scale) @ eigvecs.T
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the fitted ZCA transform."""
        return (X - self._mean) @ self._W.T
