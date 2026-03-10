import argparse
import pathlib
import sys
from typing import Any, Callable, Dict, List

import numpy as np
import yaml

from kernel_methods.classifiers import (
    FisherVectorClassifier,
    FisherVectorHOGClassifier,
    KernelRidgeClassifier,
    KernelSVM,
    MKLRidgeClassifier,
    RFFRidgeClassifier,
)
from kernel_methods.data import (
    augment_color_jitter,
    augment_with_crops,
    augment_with_flips,
    load_features,
    load_labels,
)
from kernel_methods.kernels import (
    ckn_kernel,
    color_hog_chi2_kernel,
    color_hog_intersection_kernel,
    color_hog_polynomial_kernel,
    covariance_kernel,
    hog_chi2_kernel,
    hog_ckn_concat_kernel,
    hog_intersection_kernel,
    hog_polynomial_kernel,
    hog_rbf_kernel,
    hog_scat_ckn_concat_kernel,
    hog_scat_ckn_cov_concat_kernel,
    linear_kernel,
    patch_matching_rbf_kernel,
    patch_polynomial_kernel,
    patch_rbf_kernel,
    rbf_kernel,
    scattering_ckn_concat_kernel,
    scattering_kernel,
)

KERNEL_MAP = {
    "linear_kernel": linear_kernel,
    "rbf_kernel": rbf_kernel,
    "patch_rbf_kernel": patch_rbf_kernel,
    "patch_polynomial_kernel": patch_polynomial_kernel,
    "patch_matching_rbf_kernel": patch_matching_rbf_kernel,
    "hog_rbf_kernel": hog_rbf_kernel,
    "hog_polynomial_kernel": hog_polynomial_kernel,
    "hog_chi2_kernel": hog_chi2_kernel,
    "hog_intersection_kernel": hog_intersection_kernel,
    "color_hog_polynomial_kernel": color_hog_polynomial_kernel,
    "color_hog_chi2_kernel": color_hog_chi2_kernel,
    "color_hog_intersection_kernel": color_hog_intersection_kernel,
    "ckn_kernel": ckn_kernel,
    "hog_ckn_concat_kernel": hog_ckn_concat_kernel,
    "scattering_kernel": scattering_kernel,
    "scattering_ckn_concat_kernel": scattering_ckn_concat_kernel,
    "hog_scat_ckn_concat_kernel": hog_scat_ckn_concat_kernel,
    "covariance_kernel": covariance_kernel,
    "hog_scat_ckn_cov_concat_kernel": hog_scat_ckn_cov_concat_kernel,
}

CLASSIFIER_MAP = {
    "ridge": KernelRidgeClassifier,
    "svm": KernelSVM,
    "fisher_vector": FisherVectorClassifier,
    "fisher_vector_hog": FisherVectorHOGClassifier,
    "rff": RFFRidgeClassifier,
    "mkl": MKLRidgeClassifier,
}


class ExperimentRunner:
    """Class-based runner to manage and execute modular kernel experiments seamlessly."""

    def __init__(
        self,
        data_path_X: str,
        data_path_Y: str,
        split_ratio: float = 0.8,
        seed: int = 42,
        augment: bool = False,
        augment_crops: bool = False,
        augment_jitter: bool = False,
    ):
        self.data_path_X = data_path_X
        self.data_path_Y = data_path_Y
        self.split_ratio = split_ratio
        self.seed = seed
        self.augment = augment
        self.augment_crops = augment_crops
        self.augment_jitter = augment_jitter
        self.X_train = None
        self.X_val = None
        self.y_train = None
        self.y_val = None
        self.X_full = None
        self.y_full = None
        self.results = {}

    def load_and_split_data(self) -> None:
        """Loads dataset and performs deterministic split."""
        print("Loading local cross-validation data...")
        Xtr = load_features(self.data_path_X)
        Ytr = load_labels(self.data_path_Y)
        n_samples = Xtr.shape[0]
        np.random.seed(self.seed)
        indices = np.random.permutation(n_samples)
        split_idx = int(n_samples * self.split_ratio)
        train_idx, val_idx = indices[:split_idx], indices[split_idx:]

        X_train_raw, y_train_raw = Xtr[train_idx], Ytr[train_idx]
        self.X_val, self.y_val = Xtr[val_idx], Ytr[val_idx]

        if self.augment:
            X_train_raw, y_train_raw = augment_with_flips(X_train_raw, y_train_raw)
            print("Augmented training set with horizontal flips.")

        if self.augment_crops:
            X_train_raw, y_train_raw = augment_with_crops(
                X_train_raw, y_train_raw, n_crops=3, crop_size=28, seed=self.seed
            )
            print("Augmented training set with random crops.")

        if self.augment_jitter:
            X_train_raw, y_train_raw = augment_color_jitter(
                X_train_raw, y_train_raw, brightness=0.15, contrast=0.15, seed=self.seed
            )
            print("Augmented training set with color jitter.")

        self.X_train, self.y_train = X_train_raw, y_train_raw
        self.X_full, self.y_full = Xtr, Ytr
        print(
            f"Data Split -> Train: {self.X_train.shape}, Validation: {self.X_val.shape}"
        )

    def _build_classifier(self, exp: Dict[str, Any], kwargs: Dict[str, Any]) -> Any:
        """Constructs the appropriate classifier from the experiment config."""
        clf_name = exp.get("classifier", "ridge")
        clf_cls = CLASSIFIER_MAP.get(clf_name)
        if clf_cls is None:
            raise ValueError(
                f"Unknown classifier '{clf_name}'. Choose from: {list(CLASSIFIER_MAP)}"
            )
        return clf_cls

    def run_experiment(
        self,
        name: str,
        kernel_func: Callable,
        kwargs: Dict[str, Any],
        classifier_cls: type,
    ) -> float:
        """Runs a single experiment with the specified kernel and hyperparameters."""
        print(f"\n--- Running Experiment: {name} ---")

        # MKL needs special handling: compute individual Gram matrices
        if classifier_cls is MKLRidgeClassifier:
            return self._run_mkl_experiment(name, kwargs)

        if kernel_func is not None:
            clf = classifier_cls(kernel_func=kernel_func, **kwargs)
        else:
            clf = classifier_cls(**kwargs)

        print("1. Fitting...")
        clf.fit(self.X_train, self.y_train)

        print("2. Predicting...")
        preds = clf.predict(self.X_val)
        acc = np.mean(preds == self.y_val)
        print(f"{name} Local Validation Accuracy: {acc:.4f}")

        self.results[name] = acc
        return acc

    def _run_mkl_experiment(self, name: str, kwargs: Dict[str, Any]) -> float:
        """Runs an MKL experiment computing individual feature Gram matrices."""
        from kernel_methods.kernels import compute_individual_grams

        mkl_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("lambda_reg", "lr", "n_iter", "normalize_kernels")
        }
        gram_kwargs = {k: v for k, v in kwargs.items() if k not in mkl_kwargs}

        print("1. Computing individual Gram matrices (train)...")
        K_train_list = compute_individual_grams(
            self.X_train, self.X_train, **gram_kwargs
        )
        print(
            f"   {len(K_train_list)} kernels: shapes {[K.shape for K in K_train_list]}"
        )

        print("2. Fitting MKL...")
        clf = MKLRidgeClassifier(**mkl_kwargs)
        clf.fit(K_train_list, self.y_train)
        print(f"   Learned weights: {clf.weights_}")

        print("3. Computing individual Gram matrices (test)...")
        K_test_list = compute_individual_grams(self.X_val, self.X_train, **gram_kwargs)

        print("4. Predicting...")
        preds = clf.predict_from_grams(K_test_list)
        acc = np.mean(preds == self.y_val)
        print(f"{name} Local Validation Accuracy: {acc:.4f}")

        self.results[name] = acc
        return acc

    def run_kfold_experiment(
        self,
        name: str,
        kernel_func: Callable,
        kwargs: Dict[str, Any],
        classifier_cls: type,
        k: int,
    ) -> float:
        """Runs k-fold cross-validation for more reliable accuracy estimates."""
        if self.X_full is None:
            self.load_and_split_data()

        X, y = self.X_full, self.y_full
        n = X.shape[0]
        np.random.seed(self.seed)
        indices = np.random.permutation(n)
        fold_size = n // k
        fold_accs = []

        print(f"\n--- {k}-Fold CV: {name} ---")
        for fold in range(k):
            val_idx = indices[fold * fold_size : (fold + 1) * fold_size]
            train_idx = np.concatenate(
                [indices[: fold * fold_size], indices[(fold + 1) * fold_size :]]
            )
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_va, y_va = X[val_idx], y[val_idx]

            if self.augment:
                X_tr, y_tr = augment_with_flips(X_tr, y_tr)
            if self.augment_crops:
                X_tr, y_tr = augment_with_crops(
                    X_tr, y_tr, n_crops=3, crop_size=28, seed=self.seed
                )
            if self.augment_jitter:
                X_tr, y_tr = augment_color_jitter(X_tr, y_tr, seed=self.seed)

            if kernel_func is not None:
                clf = classifier_cls(kernel_func=kernel_func, **kwargs)
            else:
                clf = classifier_cls(**kwargs)
            clf.fit(X_tr, y_tr)
            acc = np.mean(clf.predict(X_va) == y_va)
            fold_accs.append(acc)
            print(f"  Fold {fold + 1}/{k}: {acc:.4f}")

        mean_acc = float(np.mean(fold_accs))
        std_acc = float(np.std(fold_accs))
        print(f"{name} {k}-Fold CV: {mean_acc:.4f} ± {std_acc:.4f}")
        self.results[name] = mean_acc
        return mean_acc

    def _resolve_kernel(self, exp: Dict[str, Any]) -> Any:
        """Resolves a kernel function from an experiment config, supporting combinations."""
        k_name = exp.get("kernel_func")
        if k_name is None or k_name == "none":
            return None, None
        if k_name == "combined":
            components = exp.get("components", [])
            if not components:
                return None, "'combined' kernel requires a 'components' list"
            funcs, weights, kw_list = [], [], []
            for c in components:
                cn = c.get("kernel_func")
                if cn not in KERNEL_MAP:
                    return None, f"component kernel '{cn}' not found"
                funcs.append(KERNEL_MAP[cn])
                weights.append(c.get("weight", 1.0))
                kw_list.append(c.get("kwargs", {}))
            from kernel_methods.kernels import make_combined_kernel

            return make_combined_kernel(funcs, weights, kw_list), None
        if k_name not in KERNEL_MAP:
            return None, f"kernel '{k_name}' not found"
        return KERNEL_MAP[k_name], None

    def run_all(self, experiments: List[Dict[str, Any]], kfold: int = 0) -> None:
        """Executes a list of experiments sequentially, expanding sweeps."""
        if self.X_train is None:
            self.load_and_split_data()

        expanded = []
        for exp in experiments:
            swept = self._expand_sweep(exp)
            expanded.extend(swept)

        for exp in expanded:
            kernel_func, err = self._resolve_kernel(exp)
            if err:
                print(f"Skipping {exp.get('name')}: {err}")
                continue

            try:
                classifier_cls = self._build_classifier(exp, exp.get("kwargs", {}))
            except ValueError as e:
                print(f"Skipping {exp.get('name')}: {e}")
                continue

            if kfold > 1:
                self.run_kfold_experiment(
                    name=exp["name"],
                    kernel_func=kernel_func,
                    kwargs=exp.get("kwargs", {}),
                    classifier_cls=classifier_cls,
                    k=kfold,
                )
            else:
                self.run_experiment(
                    name=exp["name"],
                    kernel_func=kernel_func,
                    kwargs=exp.get("kwargs", {}),
                    classifier_cls=classifier_cls,
                )

        print("\n=== Final Results Summary ===")
        for name, acc in sorted(self.results.items(), key=lambda x: x[1], reverse=True):
            print(f"{name:<50}: {acc:.4f}")

    @staticmethod
    def _expand_sweep(exp: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Expands a config with a 'sweep' section into multiple experiments.

        The sweep section maps kwarg names to lists of values. All combinations
        (Cartesian product) are generated.

        Example YAML:
            sweep:
              w_hog: [0.1, 0.2, 0.3, 0.4]
              d: [3, 5]
        """
        sweep = exp.get("sweep")
        if not sweep:
            return [exp]

        import itertools

        keys = list(sweep.keys())
        value_lists = [
            sweep[k] if isinstance(sweep[k], list) else [sweep[k]] for k in keys
        ]

        expanded = []
        for combo in itertools.product(*value_lists):
            new_exp = {k: v for k, v in exp.items() if k != "sweep"}
            new_kwargs = dict(new_exp.get("kwargs", {}))
            sweep_label = ", ".join(f"{k}={v}" for k, v in zip(keys, combo))
            for k, v in zip(keys, combo):
                new_kwargs[k] = v
            new_exp["kwargs"] = new_kwargs
            new_exp["name"] = f"{exp.get('name', 'sweep')} [{sweep_label}]"
            expanded.append(new_exp)

        return expanded


def main():
    parser = argparse.ArgumentParser(description="Evaluate Kernel Algorithms via CLI")
    parser.add_argument(
        "--data-x",
        type=str,
        default="data/Xtr.csv",
        help="Path to training features (X)",
    )
    parser.add_argument(
        "--data-y", type=str, default="data/Ytr.csv", help="Path to training labels (Y)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiments/",
        help="Path to YAML configs file or directory",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        type=str,
        help="List of specific experiment config filenames to run (e.g. 'linear.yaml rbf.yaml'). If omitted, defaults to evaluating linear.yaml.",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Augment training data with horizontal flips before fitting.",
    )
    parser.add_argument(
        "--augment-crops",
        action="store_true",
        help="Augment training data with random crops.",
    )
    parser.add_argument(
        "--augment-jitter",
        action="store_true",
        help="Augment training data with color jitter (brightness/contrast).",
    )
    parser.add_argument(
        "--kfold",
        type=int,
        default=0,
        help="Number of folds for cross-validation (0 = use single 80/20 split).",
    )

    args = parser.parse_args()

    config_dir = pathlib.Path(args.config)
    experiments = []

    if config_dir.is_file():
        files = [config_dir]
    else:
        files = []
        if args.experiments:
            for exp_name in args.experiments:
                if not exp_name.endswith(".yaml") and not exp_name.endswith(".yml"):
                    exp_name += ".yaml"
                files.append(config_dir / exp_name)
        else:
            available = list(config_dir.glob("*.yaml")) + list(config_dir.glob("*.yml"))
            if available:
                linear_default = config_dir / "linear.yaml"
                files = (
                    [linear_default] if linear_default in available else [available[0]]
                )
                print(
                    f"No explicit --experiments specified. Defaulting to a single experiment: {files[0].name}"
                )

    for file_path in sorted(files):
        if not file_path.exists():
            print(f"Experiment config {file_path} not found.")
            continue
        with open(file_path, "r") as f:
            exp = yaml.safe_load(f)
            if exp:
                experiments.append(exp)

    if not experiments:
        print(f"No experiments found in {args.config}")
        sys.exit(1)

    runner = ExperimentRunner(
        data_path_X=args.data_x,
        data_path_Y=args.data_y,
        augment=args.augment,
        augment_crops=args.augment_crops,
        augment_jitter=args.augment_jitter,
    )

    runner.run_all(experiments, kfold=args.kfold)


if __name__ == "__main__":
    main()
