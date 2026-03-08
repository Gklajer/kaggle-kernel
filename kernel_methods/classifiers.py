"""Base classifier implementations utilizing kernel operators."""

from typing import Any, Callable, Dict, Optional

import numpy as np
import scipy.linalg

from kernel_methods.kernels import linear_kernel


class KernelRidgeClassifier:
    """
    Multiclass Kernel Ridge Regression Classifier using One-Vs-Rest strategy.
    Optimized mathematically via standard closed-form matrix formulation.
    """

    def __init__(
        self,
        kernel_func: Callable[..., np.ndarray] = linear_kernel,
        lambda_reg: float = 0.1,
        **kernel_kwargs: Any,
    ):
        """
        Args:
            kernel_func: Function to compute the Gram matrix.
            lambda_reg: Ridge regularization parameter.
            **kernel_kwargs: Additional parameters passed strictly to the kernel function.
        """
        self.kernel_func = kernel_func
        self.lambda_reg = lambda_reg
        self.kernel_kwargs: Dict[str, Any] = kernel_kwargs
        self.alpha: Optional[np.ndarray] = None
        self.X_train: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fits the Ridge classifier on training arrays.

        Args:
            X: Array of shape (n_samples, n_features)
            y: Target class array of shape (n_samples,)
        """
        self.X_train = X
        self.classes_ = np.unique(y)
        n_samples = X.shape[0]
        n_classes = len(self.classes_)

        # Convert simple multiclass integer labels into One-Vs-Rest (+1, -1) representation bounds
        y_onehot = np.full((n_samples, n_classes), -1.0)
        for i, c in enumerate(self.classes_):
            y_onehot[y == c, i] = 1.0

        # Construct the fundamental Kernel Gram matrix
        K = self.kernel_func(X, X, **self.kernel_kwargs)

        # Closed form Ridge algebraic solution: (K + lambda * n * I) * alpha = Y
        reg_matrix = K + (self.lambda_reg * n_samples) * np.eye(n_samples)

        # scipy.linalg.solve is strictly numerically stable compared to computing inverted matrix directly
        self.alpha = scipy.linalg.solve(reg_matrix, y_onehot, assume_a="pos")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict multiclass labels for test set strictly.

        Args:
            X: Test array of shape (n_test_samples, n_features)

        Returns:
            Predicted class array of shape (n_test_samples,)
        """
        if self.alpha is None or self.X_train is None or self.classes_ is None:
            raise ValueError("Classifier must be fitted prior to predicting")

        K_test = self.kernel_func(X, self.X_train, **self.kernel_kwargs)
        pred_scores = K_test @ self.alpha

        # Determine highest projection dimension axis
        return self.classes_[np.argmax(pred_scores, axis=1)]
