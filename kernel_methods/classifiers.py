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
        normalize_kernel: bool = False,
        **kernel_kwargs: Any,
    ):
        """
        Args:
            kernel_func: Function to compute the Gram matrix.
            lambda_reg: Ridge regularization parameter.
            normalize_kernel: If True, applies cosine normalization to the Gram matrix
                so that K(x,x)=1 for all samples, removing magnitude bias.
            **kernel_kwargs: Additional parameters passed strictly to the kernel function.
        """
        self.kernel_func = kernel_func
        self.lambda_reg = lambda_reg
        self.normalize_kernel = normalize_kernel
        self.kernel_kwargs: Dict[str, Any] = kernel_kwargs
        self.alpha: Optional[np.ndarray] = None
        self.X_train: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None
        self._train_kernel_diag: Optional[np.ndarray] = None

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

        if self.normalize_kernel:
            diag = np.sqrt(np.diag(K))
            self._train_kernel_diag = np.where(diag == 0, 1.0, diag)
            K = K / np.outer(self._train_kernel_diag, self._train_kernel_diag)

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

        if self.normalize_kernel and self._train_kernel_diag is not None:
            K_test_self = self.kernel_func(X, X, **self.kernel_kwargs)
            test_diag = np.sqrt(np.diag(K_test_self))
            test_diag = np.where(test_diag == 0, 1.0, test_diag)
            K_test = K_test / np.outer(test_diag, self._train_kernel_diag)

        pred_scores = K_test @ self.alpha

        # Determine highest projection dimension axis
        return self.classes_[np.argmax(pred_scores, axis=1)]


class KernelSVM:
    """
    Multiclass Kernel SVM using One-Vs-Rest strategy with dual coordinate descent.
    Minimizes hinge loss with L2 regularization, leveraging support vectors for sparsity.
    """

    def __init__(
        self,
        kernel_func: Callable[..., np.ndarray] = linear_kernel,
        C: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-4,
        normalize_kernel: bool = False,
        **kernel_kwargs: Any,
    ):
        """
        Args:
            kernel_func: Function to compute the Gram matrix.
            C: Regularization parameter (larger = less regularization).
            max_iter: Maximum number of coordinate descent iterations.
            tol: Convergence tolerance for dual variable updates.
            normalize_kernel: If True, applies cosine normalization to the Gram matrix.
            **kernel_kwargs: Additional parameters passed to the kernel function.
        """
        self.kernel_func = kernel_func
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self.normalize_kernel = normalize_kernel
        self.kernel_kwargs: Dict[str, Any] = kernel_kwargs
        self.alpha: Optional[np.ndarray] = None
        self.X_train: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None
        self._train_kernel_diag: Optional[np.ndarray] = None

    def _fit_binary(self, K: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fits a binary SVM in dual form via coordinate descent."""
        n = len(y)
        alpha = np.zeros(n)
        Ky = K * np.outer(y, y)  # Q[i,j] = y_i y_j K_ij

        for _ in range(self.max_iter):
            max_delta = 0.0
            for i in range(n):
                # Gradient of dual w.r.t. alpha_i: 1 - sum_j Q[i,j] * alpha[j]
                # = 1 - Ky[i] @ alpha  (Ky already encodes both y[i] and y[j])
                grad_i = 1.0 - Ky[i] @ alpha
                # Clipped coordinate ascent step: alpha_i stays in [0, C]
                alpha_new = np.clip(alpha[i] + grad_i / (Ky[i, i] + 1e-8), 0.0, self.C)
                max_delta = max(max_delta, abs(alpha_new - alpha[i]))
                alpha[i] = alpha_new
            if max_delta < self.tol:
                break

        return alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fits the SVM classifier on training arrays.

        Args:
            X: Array of shape (n_samples, n_features)
            y: Target class array of shape (n_samples,)
        """
        self.X_train = X
        self.classes_ = np.unique(y)
        n_samples = X.shape[0]
        n_classes = len(self.classes_)

        K = self.kernel_func(X, X, **self.kernel_kwargs)

        if self.normalize_kernel:
            diag = np.sqrt(np.diag(K))
            self._train_kernel_diag = np.where(diag == 0, 1.0, diag)
            K = K / np.outer(self._train_kernel_diag, self._train_kernel_diag)

        # Store dual variables: alpha_c[i] = signed dual for class c at point i
        self.alpha = np.zeros((n_samples, n_classes))

        for ci, c in enumerate(self.classes_):
            y_binary = np.where(y == c, 1.0, -1.0)
            alpha_c = self._fit_binary(K, y_binary)
            # Decision function: f_c(x) = sum_i alpha_c[i] * y_i * K(x, x_i)
            self.alpha[:, ci] = alpha_c * y_binary

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict multiclass labels for test set.

        Args:
            X: Test array of shape (n_test_samples, n_features)

        Returns:
            Predicted class array of shape (n_test_samples,)
        """
        if self.alpha is None or self.X_train is None or self.classes_ is None:
            raise ValueError("Classifier must be fitted prior to predicting")

        K_test = self.kernel_func(X, self.X_train, **self.kernel_kwargs)

        if self.normalize_kernel and self._train_kernel_diag is not None:
            K_test_self = self.kernel_func(X, X, **self.kernel_kwargs)
            test_diag = np.sqrt(np.diag(K_test_self))
            test_diag = np.where(test_diag == 0, 1.0, test_diag)
            K_test = K_test / np.outer(test_diag, self._train_kernel_diag)

        scores = K_test @ self.alpha
        return self.classes_[np.argmax(scores, axis=1)]
