"""Base classifier implementations utilizing kernel operators."""

from typing import Any, Callable, Dict, List, Optional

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


class OneVsOneKernelRidgeClassifier:
    """Multiclass kernel ridge using one-vs-one pairwise binary models."""

    def __init__(
        self,
        kernel_func: Callable[..., np.ndarray] = linear_kernel,
        lambda_reg: float = 0.1,
        normalize_kernel: bool = False,
        **kernel_kwargs: Any,
    ):
        self.kernel_func = kernel_func
        self.lambda_reg = lambda_reg
        self.normalize_kernel = normalize_kernel
        self.kernel_kwargs: Dict[str, Any] = kernel_kwargs
        self.classes_: Optional[np.ndarray] = None
        self.models_: List[tuple[int, int, KernelRidgeClassifier]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit one binary kernel ridge model for each class pair."""
        self.classes_ = np.unique(y)
        self.models_ = []

        for i, class_i in enumerate(self.classes_):
            for class_j in self.classes_[i + 1 :]:
                mask = (y == class_i) | (y == class_j)
                model = KernelRidgeClassifier(
                    kernel_func=self.kernel_func,
                    lambda_reg=self.lambda_reg,
                    normalize_kernel=self.normalize_kernel,
                    **self.kernel_kwargs,
                )
                model.fit(X[mask], y[mask])
                self.models_.append((class_i, class_j, model))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict by majority vote over all pairwise binary models."""
        if self.classes_ is None or not self.models_:
            raise ValueError("Classifier must be fitted prior to predicting")

        votes = np.zeros((X.shape[0], len(self.classes_)), dtype=np.int32)
        class_to_index = {label: idx for idx, label in enumerate(self.classes_)}

        for _, _, model in self.models_:
            preds = model.predict(X)
            for sample_idx, pred in enumerate(preds):
                votes[sample_idx, class_to_index[pred]] += 1

        return self.classes_[np.argmax(votes, axis=1)]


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


class FisherVectorClassifier:
    """
    Image classifier using Fisher Vector encoding with primal ridge regression.
    Extracts dense local patches, fits PCA + GMM, encodes images as Fisher Vectors,
    and trains a linear classifier in primal form (no Gram matrix needed).
    """

    def __init__(
        self,
        kernel_func: Optional[Callable[..., np.ndarray]] = None,
        lambda_reg: float = 0.001,
        n_gmm_components: int = 64,
        n_pca_components: int = 64,
        patch_size: int = 6,
        patch_stride: int = 2,
        n_fit_images: int = 2000,
        n_gmm_samples: int = 50000,
        gmm_max_iter: int = 100,
        **kwargs: Any,
    ):
        self.lambda_reg = lambda_reg
        self.n_gmm_components = n_gmm_components
        self.n_pca_components = n_pca_components
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.n_fit_images = n_fit_images
        self.n_gmm_samples = n_gmm_samples
        self.gmm_max_iter = gmm_max_iter
        self.pca_mean: Optional[np.ndarray] = None
        self.pca_components: Optional[np.ndarray] = None
        self.gmm_weights: Optional[np.ndarray] = None
        self.gmm_means: Optional[np.ndarray] = None
        self.gmm_variances: Optional[np.ndarray] = None
        self.W: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None

    def _extract_patches(self, X: np.ndarray) -> np.ndarray:
        """Extracts and L2-normalizes dense patches from images."""
        from kernel_methods.kernels import extract_patches

        patches = extract_patches(
            X,
            patch_shape=(3, self.patch_size, self.patch_size),
            stride=self.patch_stride,
        )
        norms = np.linalg.norm(patches, axis=2, keepdims=True) + 1e-10
        return patches / norms

    def _fit_encoding(self, X: np.ndarray) -> None:
        """Fits PCA and GMM on a subset of training patches."""
        from kernel_methods.features import apply_pca, fit_gmm, fit_pca

        N = X.shape[0]
        rng = np.random.RandomState(42)

        n_fit = min(N, self.n_fit_images)
        img_idx = rng.choice(N, n_fit, replace=False)
        patches = self._extract_patches(X[img_idx])
        all_patches = patches.reshape(-1, patches.shape[-1])

        n_sub = min(self.n_gmm_samples, all_patches.shape[0])
        sub_idx = rng.choice(all_patches.shape[0], n_sub, replace=False)
        sub_patches = all_patches[sub_idx]

        print(f"  Fitting PCA ({sub_patches.shape[1]}→{self.n_pca_components} dims)...")
        self.pca_mean, self.pca_components = fit_pca(sub_patches, self.n_pca_components)

        sub_pca = apply_pca(sub_patches, self.pca_mean, self.pca_components)
        print(
            f"  Fitting GMM ({self.n_gmm_components} components, "
            f"{sub_pca.shape[0]} samples)..."
        )
        self.gmm_weights, self.gmm_means, self.gmm_variances = fit_gmm(
            sub_pca, n_components=self.n_gmm_components, max_iter=self.gmm_max_iter
        )

    def _encode(self, X: np.ndarray) -> np.ndarray:
        """Encodes all images as Fisher Vectors using batched encoding."""
        from kernel_methods.features import fisher_vector_encode_batch

        N = X.shape[0]
        fv_dim = 2 * self.n_gmm_components * self.pca_components.shape[0]
        FVs = np.zeros((N, fv_dim))

        batch_size = 100
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            patches = self._extract_patches(X[start:end])  # (B, T, raw_D)
            # Apply PCA to each patch
            B, T, raw_D = patches.shape
            patches_flat = patches.reshape(B * T, raw_D)
            from kernel_methods.features import apply_pca

            patches_pca = apply_pca(patches_flat, self.pca_mean, self.pca_components)
            patches_pca = patches_pca.reshape(B, T, -1)
            FVs[start:end] = fisher_vector_encode_batch(
                patches_pca, self.gmm_weights, self.gmm_means, self.gmm_variances
            )
            if start % 1000 == 0:
                print(f"    encoded {start}/{N}", flush=True)

        return FVs

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fits the Fisher Vector classifier."""
        self.classes_ = np.unique(y)
        n_samples = X.shape[0]
        n_classes = len(self.classes_)

        print("Fisher Vector: fitting encoding pipeline...")
        self._fit_encoding(X)

        print("Fisher Vector: encoding training images...")
        FVs = self._encode(X)

        print("Fisher Vector: solving primal ridge regression...")
        y_onehot = np.full((n_samples, n_classes), -1.0)
        for i, c in enumerate(self.classes_):
            y_onehot[y == c, i] = 1.0

        D = FVs.shape[1]
        if D <= n_samples:
            # Primal form: solve (F^T F + λnI_D) W = F^T Y — O(D²N + D³)
            A = FVs.T @ FVs + (self.lambda_reg * n_samples) * np.eye(D)
            self.W = scipy.linalg.solve(A, FVs.T @ y_onehot, assume_a="pos")
            self._solve_mode = "primal"
        else:
            # Dual form: solve (F F^T + λnI_N) α = Y, then W = F^T α — O(N²D + N³)
            G = FVs @ FVs.T + (self.lambda_reg * n_samples) * np.eye(n_samples)
            alpha = scipy.linalg.solve(G, y_onehot, assume_a="pos")
            self.W = FVs.T @ alpha
            self._solve_mode = "dual"

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts class labels for test images."""
        if self.W is None or self.classes_ is None:
            raise ValueError("Classifier must be fitted prior to predicting")

        FVs = self._encode(X)
        scores = FVs @ self.W
        return self.classes_[np.argmax(scores, axis=1)]


class FisherVectorHOGClassifier:
    """
    Combines Fisher Vector encoding with Color HOG features, then applies a
    polynomial kernel ridge classifier. This was the pre-deep-learning SOTA
    pipeline for image classification.
    """

    def __init__(
        self,
        kernel_func: Optional[Callable[..., np.ndarray]] = None,
        lambda_reg: float = 0.0001,
        n_gmm_components: int = 128,
        n_pca_components: int = 64,
        patch_size: int = 8,
        patch_stride: int = 2,
        gmm_max_iter: int = 100,
        poly_degree: int = 3,
        poly_c: float = 1.0,
        **kwargs: Any,
    ):
        self.fv_clf = FisherVectorClassifier(
            n_gmm_components=n_gmm_components,
            n_pca_components=n_pca_components,
            patch_size=patch_size,
            patch_stride=patch_stride,
            gmm_max_iter=gmm_max_iter,
        )
        self.lambda_reg = lambda_reg
        self.poly_degree = poly_degree
        self.poly_c = poly_c
        self.hog_kwargs: Dict[str, Any] = {
            k: v
            for k, v in kwargs.items()
            if k in ("cell_size", "n_bins", "block_size")
        }
        self.ridge: Optional[KernelRidgeClassifier] = None
        self.classes_: Optional[np.ndarray] = None

    def _combined_features(self, X: np.ndarray) -> np.ndarray:
        """Concatenates Fisher Vector + L2-normalized Color HOG features."""
        from kernel_methods.kernels import extract_color_hog_features

        FVs = self.fv_clf._encode(X)
        HOG = extract_color_hog_features(X, **self.hog_kwargs)
        norms = np.linalg.norm(HOG, axis=1, keepdims=True) + 1e-10
        HOG = HOG / norms
        return np.hstack([FVs, HOG])

    @staticmethod
    def _poly_kernel(
        X1: np.ndarray, X2: np.ndarray, d: int = 3, c: float = 1.0
    ) -> np.ndarray:
        return (X1 @ X2.T + c) ** d

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.classes_ = np.unique(y)
        print("FV+HOG: fitting FV encoding pipeline...")
        self.fv_clf._fit_encoding(X)
        print("FV+HOG: encoding + HOG features...")
        features = self._combined_features(X)
        print(
            f"FV+HOG: combined dim = {features.shape[1]}, fitting poly(d={self.poly_degree}) ridge..."
        )
        self.ridge = KernelRidgeClassifier(
            kernel_func=self._poly_kernel,
            lambda_reg=self.lambda_reg,
            normalize_kernel=True,
            d=self.poly_degree,
            c=self.poly_c,
        )
        self.ridge.fit(features, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.ridge is None or self.classes_ is None:
            raise ValueError("Classifier must be fitted prior to predicting")
        features = self._combined_features(X)
        return self.ridge.predict(features)


class RFFRidgeClassifier:
    """
    Ridge classifier using Random Fourier Features to approximate RBF kernels.
    Transforms inputs via z(x) = sqrt(2/D) * cos(Wx + b) and solves ridge
    regression in primal form, avoiding the O(n^2) Gram matrix.
    Supports stacking multiple bandwidths for multi-scale kernel approximation.
    """

    def __init__(
        self,
        kernel_func: Optional[Callable[..., np.ndarray]] = None,
        sigma: float = 1.0,
        n_random_features: int = 2048,
        lambda_reg: float = 0.001,
        feature_type: str = "raw",
        seed: int = 42,
        **kwargs: Any,
    ):
        self.sigmas = [sigma] if isinstance(sigma, (int, float)) else list(sigma)
        self.n_random_features = n_random_features
        self.lambda_reg = lambda_reg
        self.feature_type = feature_type
        self.seed = seed
        self.feature_kwargs: Dict[str, Any] = dict(kwargs)
        self.W_rff: Optional[list] = None
        self.b_rff: Optional[list] = None
        self.W: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None
        self._feature_state: Dict[str, Any] = {}

    def _extract_base_features(self, X: np.ndarray) -> np.ndarray:
        """Optionally transforms raw pixels to HOG features before RFF."""
        if self.feature_type == "raw_zca":
            from kernel_methods.data import ZCAWhitening

            zca = self._feature_state.get("zca")
            if zca is None:
                zca = ZCAWhitening()
                zca.fit(X)
                self._feature_state["zca"] = zca
            return zca.transform(X)
        if self.feature_type == "hog":
            from kernel_methods.kernels import extract_hog_features

            return extract_hog_features(X, **self.feature_kwargs)
        elif self.feature_type == "color_hog":
            from kernel_methods.kernels import extract_color_hog_features

            return extract_color_hog_features(X, **self.feature_kwargs)
        elif self.feature_type == "hog_scat_cov":
            from kernel_methods.kernels import extract_hog_scat_cov_features

            return extract_hog_scat_cov_features(X, **self.feature_kwargs)
        elif self.feature_type == "hog_scat_cov_ckn":
            from kernel_methods.kernels import extract_hog_scat_cov_ckn_features

            extractor = self._feature_state.get("ckn_extractor")
            if extractor is None:
                features, extractor = extract_hog_scat_cov_ckn_features(
                    X,
                    X_fit=X,
                    ckn_extractor=None,
                    **self.feature_kwargs,
                )
                self._feature_state["ckn_extractor"] = extractor
                return features

            features, _ = extract_hog_scat_cov_ckn_features(
                X,
                ckn_extractor=extractor,
                **self.feature_kwargs,
            )
            return features
        return X

    def _rff_transform(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """
        Applies Random Fourier Feature mapping: z(x) = sqrt(2/D) * cos(Wx + b).
        Supports stacking features from multiple sigma values.
        """
        if fit:
            rng = np.random.RandomState(self.seed)
            d = X.shape[1]
            self.W_rff = []
            self.b_rff = []
            for sigma in self.sigmas:
                W = rng.randn(d, self.n_random_features) / sigma
                b = rng.uniform(0, 2 * np.pi, self.n_random_features)
                self.W_rff.append(W)
                self.b_rff.append(b)

        parts = []
        for W, b in zip(self.W_rff, self.b_rff):
            Z = np.cos(X @ W + b) * np.sqrt(2.0 / self.n_random_features)
            parts.append(Z)

        return np.hstack(parts) if len(parts) > 1 else parts[0]

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fits the RFF ridge classifier in primal form."""
        self.classes_ = np.unique(y)
        n_samples = X.shape[0]
        n_classes = len(self.classes_)

        features = self._extract_base_features(X)
        Z = self._rff_transform(features, fit=True)

        y_onehot = np.full((n_samples, n_classes), -1.0)
        for i, c in enumerate(self.classes_):
            y_onehot[y == c, i] = 1.0

        D = Z.shape[1]
        if D <= n_samples:
            # Primal form: (Z^T Z + λnI_D) W = Z^T Y
            A = Z.T @ Z + (self.lambda_reg * n_samples) * np.eye(D)
            self.W = scipy.linalg.solve(A, Z.T @ y_onehot, assume_a="pos")
        else:
            # Dual form: (Z Z^T + λnI_N) α = Y, then W = Z^T α
            G = Z @ Z.T + (self.lambda_reg * n_samples) * np.eye(n_samples)
            alpha = scipy.linalg.solve(G, y_onehot, assume_a="pos")
            self.W = Z.T @ alpha

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts class labels using RFF-transformed features."""
        if self.W is None or self.classes_ is None:
            raise ValueError("Classifier must be fitted prior to predicting")

        features = self._extract_base_features(X)
        Z = self._rff_transform(features, fit=False)
        scores = Z @ self.W
        return self.classes_[np.argmax(scores, axis=1)]


class MKLRidgeClassifier:
    """Multiple Kernel Learning Ridge Classifier.

    Learns optimal convex combination weights for a set of pre-computed kernel
    (Gram) matrices using SimpleMKL-style gradient descent on the kernel weights,
    with ridge regression as the inner solver.

    The weight update follows the projected gradient on the simplex:
        η_m ← η_m - lr * ∂L/∂η_m, then project onto the probability simplex.
    The gradient ∂L/∂η_m = -trace(α α^T K_m) for each kernel m.
    """

    def __init__(
        self,
        lambda_reg: float = 1e-5,
        lr: float = 0.01,
        n_iter: int = 20,
        normalize_kernels: bool = True,
    ):
        self.lambda_reg = lambda_reg
        self.lr = lr
        self.n_iter = n_iter
        self.normalize_kernels = normalize_kernels
        self.weights_: Optional[np.ndarray] = None
        self.alpha: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None

    @staticmethod
    def _cosine_normalize(K: np.ndarray) -> tuple:
        """Cosine-normalize a Gram matrix so that K(x,x) = 1.

        Returns (K_normalized, diag_sqrt) for reuse on test matrices.
        """
        diag = np.sqrt(np.diag(K))
        diag = np.where(diag == 0, 1.0, diag)
        return K / np.outer(diag, diag), diag

    @staticmethod
    def _cosine_normalize_test(
        K_test: np.ndarray,
        train_diag: np.ndarray,
        test_diag: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Normalize a test Gram matrix using stored training diagonals.

        For a test matrix K(x_test, x_train), normalize columns by training
        diag and rows by test self-kernel estimates.
        """
        if test_diag is None:
            return K_test / train_diag[None, :]
        return K_test / np.outer(test_diag, train_diag)

    @staticmethod
    def _project_simplex(v: np.ndarray) -> np.ndarray:
        """Projects vector v onto the probability simplex (Duchi et al. 2008)."""
        n = len(v)
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1.0
        rho = np.nonzero(u * np.arange(1, n + 1) > cssv)[0][-1]
        theta = cssv[rho] / (rho + 1.0)
        return np.maximum(v - theta, 0.0)

    def fit(
        self,
        K_list_train: List[np.ndarray],
        y: np.ndarray,
    ) -> None:
        """Fit the MKL classifier on pre-computed training Gram matrices.

        Args:
            K_list_train: List of M Gram matrices, each (n_train, n_train).
            y: Label array (n_train,).
        """
        self.classes_ = np.unique(y)
        n = K_list_train[0].shape[0]
        M = len(K_list_train)
        n_classes = len(self.classes_)

        # Optionally cosine-normalize each kernel
        self._train_diags: list = []
        if self.normalize_kernels:
            normed = []
            for K in K_list_train:
                K_n, d = self._cosine_normalize(K)
                normed.append(K_n)
                self._train_diags.append(d)
            K_list_train = normed
        self._K_train_list = K_list_train

        # One-hot encode labels
        Y = np.full((n, n_classes), -1.0)
        for i, c in enumerate(self.classes_):
            Y[y == c, i] = 1.0

        # Initialize uniform weights
        eta = np.ones(M) / M

        for _ in range(self.n_iter):
            # Combined kernel
            K_comb = sum(eta[m] * K_list_train[m] for m in range(M))
            reg = K_comb + (self.lambda_reg * n) * np.eye(n)
            alpha = scipy.linalg.solve(reg, Y, assume_a="pos")

            # Gradient w.r.t. each kernel weight
            # ∂L/∂η_m = -trace(alpha @ alpha.T @ K_m) = -sum(alpha * (K_m @ alpha))
            grad = np.array(
                [-np.sum(alpha * (K_list_train[m] @ alpha)) for m in range(M)]
            )
            # Normalize gradient to prevent scale-driven collapse
            grad_norm = np.linalg.norm(grad)
            if grad_norm > 0:
                grad = grad / grad_norm
            eta = self._project_simplex(eta - self.lr * grad)
            # Avoid degenerate zero weights
            eta = np.maximum(eta, 1e-8)
            eta /= eta.sum()

        self.weights_ = eta
        self.alpha = alpha

    def predict_from_grams(
        self,
        K_list_test: List[np.ndarray],
        K_list_test_self: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """Predict using pre-computed test Gram matrices.

        Args:
            K_list_test: List of M Gram matrices, each (n_test, n_train).
            K_list_test_self: Optional list of M self-Gram matrices, each
                (n_test, n_test), used for exact cosine normalization.

        Returns:
            Predicted labels (n_test,).
        """
        if self.alpha is None or self.weights_ is None or self.classes_ is None:
            raise ValueError("Classifier must be fitted prior to predicting")

        # Normalize test Grams using stored training diagonals
        if self.normalize_kernels and self._train_diags:
            test_diags = None
            if K_list_test_self is not None:
                test_diags = []
                for K_self in K_list_test_self:
                    diag = np.sqrt(np.diag(K_self))
                    test_diags.append(np.where(diag == 0, 1.0, diag))
            K_list_test = [
                self._cosine_normalize_test(
                    K,
                    train_diag,
                    None if test_diags is None else test_diags[idx],
                )
                for idx, (K, train_diag) in enumerate(
                    zip(K_list_test, self._train_diags)
                )
            ]

        M = len(K_list_test)
        K_comb = sum(self.weights_[m] * K_list_test[m] for m in range(M))
        scores = K_comb @ self.alpha
        return self.classes_[np.argmax(scores, axis=1)]
