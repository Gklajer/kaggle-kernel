"""Local cross-validation framework to test kernel algorithms without burning Kaggle submissions."""

import numpy as np
import pandas as pd

from kernel_methods.classifiers import KernelRidgeClassifier
from kernel_methods.kernels import linear_kernel, rbf_kernel


def evaluate_model() -> None:
    print("Loading local cross-validation data...")
    # Read the data natively for validation without touching Xte.csv completely
    Xtr = np.array(
        pd.read_csv("data/Xtr.csv", header=None, sep=",", usecols=range(3072))
    )
    Ytr = np.array(pd.read_csv("data/Ytr.csv", sep=",", usecols=[1])).squeeze()

    n_samples = Xtr.shape[0]

    # Deterministic local split (80% Train, 20% Val)
    np.random.seed(42)
    indices = np.random.permutation(n_samples)
    split_idx = int(n_samples * 0.8)

    train_idx, val_idx = indices[:split_idx], indices[split_idx:]
    X_train, y_train = Xtr[train_idx], Ytr[train_idx]
    X_val, y_val = Xtr[val_idx], Ytr[val_idx]

    print(f"Data Split -> Train: {X_train.shape}, Validation: {X_val.shape}")

    # ===== EXPERIMENT 1: LINEAR KERNEL RIDGE =====
    print("\n--- Running Baseline: Linear Kernel Ridge ---")
    # Features need scaling for image data inherently (0-255 bound to 0-1 or standardize)
    # Applying simple division by 255 to restrict dot product bounding issues
    X_train_scaled = X_train / 255.0
    X_val_scaled = X_val / 255.0

    clf_linear = KernelRidgeClassifier(kernel_func=linear_kernel, lambda_reg=0.1)

    print("1. Fitting...")
    clf_linear.fit(X_train_scaled, y_train)

    print("2. Predicting...")
    preds = clf_linear.predict(X_val_scaled)
    acc = np.mean(preds == y_val)
    print(f"Local Validation Accuracy: {acc:.4f}")

    print("\n--- Running Experiment: RBF Kernel Ridge ---")
    clf_rbf = KernelRidgeClassifier(kernel_func=rbf_kernel, lambda_reg=0.1, sigma=25.0)
    print("1. Fitting...")
    clf_rbf.fit(X_train_scaled, y_train)
    print("2. Predicting...")
    preds_rbf = clf_rbf.predict(X_val_scaled)
    acc_rbf = np.mean(preds_rbf == y_val)
    print(f"RBF Local Validation Accuracy: {acc_rbf:.4f}")


if __name__ == "__main__":
    evaluate_model()
