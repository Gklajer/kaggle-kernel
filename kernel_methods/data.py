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
