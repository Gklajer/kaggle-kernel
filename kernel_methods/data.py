import os

import numpy as np
import pandas as pd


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
