import argparse
import sys
import os
import json
import datetime
from typing import Any, Callable, Dict, List

try:
    import requests
except ImportError:
    requests = None

import numpy as np
import pandas as pd

from kernel_methods.classifiers import (
    MKLRidgeClassifier,
)
from kernel_methods.data import (
    apply_augmentations,
    load_features,
    load_labels,
)
from kernel_methods.experiment import (
    build_classifier,
    load_experiment_configs,
    resolve_kernel,
    resolve_shared_augmentation_config,
)


class ExperimentRunner:
    """Class-based runner to manage and execute modular kernel experiments seamlessly."""

    def __init__(
        self,
        data_path_X: str,
        data_path_Y: str,
        split_ratio: float = 0.8,
        seed: int = 42,
        augmentation_config: Dict[str, Any] | None = None,
    ):
        self.data_path_X = data_path_X
        self.data_path_Y = data_path_Y
        self.split_ratio = split_ratio
        self.seed = seed
        self.augmentation_config = augmentation_config or {}
        self.X_train = None
        self.X_val = None
        self.y_train = None
        self.y_val = None
        self.X_full = None
        self.y_full = None
        self.results = {}

    def _log_and_notify(self, name: str, acc: float) -> None:
        """Logs the experiment result locally and optionally sends it to a Discord webhook."""
        # 1. Local JSONL logging
        log_entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "experiment": name,
            "validation_accuracy": acc,
            "augmentation_config": self.augmentation_config,
        }
        os.makedirs("logs", exist_ok=True)
        with open("logs/results.jsonl", "a") as f:
            f.write(json.dumps(log_entry) + "\n")
        
        # 2. Discord Webhook
        discord_url = os.environ.get("DISCORD_WEBHOOK_URL")
        if discord_url and requests:
            try:
                payload = {
                    "content": f"🚀 **Experiment Completed!**\n**Config**: `{name}`\n**Accuracy**: `{acc:.4f}`\n**Augmentations**: `{self.augmentation_config}`"
                }
                requests.post(discord_url, json=payload, timeout=5)
            except Exception as e:
                print(f"Warning: Failed to send Discord webhook: {e}")

    def load_full_data(self) -> None:
        """Load the full training data and apply the shared augmentation policy."""
        print("Loading full training data...")
        Xtr = load_features(self.data_path_X)
        Ytr = load_labels(self.data_path_Y)

        Xtr, Ytr, aug_steps = apply_augmentations(
            Xtr,
            Ytr,
            augmentation_config=self.augmentation_config,
            seed=self.seed,
        )
        for step in aug_steps:
            print(f"Augmented full training set with {step}.")

        self.X_full = Xtr
        self.y_full = Ytr
        print(f"Full training data shape: {self.X_full.shape}")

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

        X_train_raw, y_train_raw, aug_steps = apply_augmentations(
            X_train_raw,
            y_train_raw,
            augmentation_config=self.augmentation_config,
            seed=self.seed,
        )
        for step in aug_steps:
            print(f"Augmented training set with {step}.")

        self.X_train, self.y_train = X_train_raw, y_train_raw
        self.X_full, self.y_full = Xtr, Ytr
        print(
            f"Data Split -> Train: {self.X_train.shape}, Validation: {self.X_val.shape}"
        )

    def _build_classifier(self, exp: Dict[str, Any], kwargs: Dict[str, Any]) -> Any:
        """Constructs the appropriate classifier from the experiment config."""
        return build_classifier(exp)

    @staticmethod
    def _split_mkl_kwargs(
        kwargs: Dict[str, Any],
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """Split MKL classifier kwargs from per-kernel feature kwargs."""
        mkl_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("lambda_reg", "lr", "n_iter", "normalize_kernels")
        }
        gram_kwargs = {k: v for k, v in kwargs.items() if k not in mkl_kwargs}
        return mkl_kwargs, gram_kwargs

    @staticmethod
    def _write_predictions(predictions: np.ndarray, output_path: str) -> None:
        """Write Kaggle-style prediction CSV."""
        dataframe = pd.DataFrame({"Prediction": predictions})
        dataframe.index += 1
        dataframe.to_csv(output_path, index_label="Id")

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
        self._log_and_notify(name, acc)
        return acc

    def _run_mkl_experiment(self, name: str, kwargs: Dict[str, Any]) -> float:
        """Runs an MKL experiment computing individual feature Gram matrices."""
        from kernel_methods.kernels import compute_individual_grams

        mkl_kwargs, gram_kwargs = self._split_mkl_kwargs(kwargs)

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
        K_test_self_list = compute_individual_grams(
            self.X_val, self.X_val, **gram_kwargs
        )

        print("4. Predicting...")
        preds = clf.predict_from_grams(K_test_list, K_test_self_list)
        acc = np.mean(preds == self.y_val)
        print(f"{name} Local Validation Accuracy: {acc:.4f}")

        self.results[name] = acc
        self._log_and_notify(name, acc)
        return acc

    def train_full_and_predict(
        self,
        exp: Dict[str, Any],
        data_test_path: str,
        output_path: str,
    ) -> np.ndarray:
        """Fit one experiment on the full training set and export test predictions."""
        if self.X_full is None or self.y_full is None:
            self.load_full_data()

        Xte = load_features(data_test_path)
        kernel_func, err = self._resolve_kernel(exp)
        if err:
            raise ValueError(err)

        classifier_cls = self._build_classifier(exp, exp.get("kwargs", {}))
        kwargs = exp.get("kwargs", {})
        print(f"\n--- Full-Data Training: {exp['name']} ---")

        if classifier_cls is MKLRidgeClassifier:
            from kernel_methods.kernels import compute_individual_grams

            mkl_kwargs, gram_kwargs = self._split_mkl_kwargs(kwargs)
            print("1. Computing individual Gram matrices (train)...")
            K_train_list = compute_individual_grams(
                self.X_full, self.X_full, **gram_kwargs
            )

            print("2. Fitting MKL...")
            clf = MKLRidgeClassifier(**mkl_kwargs)
            clf.fit(K_train_list, self.y_full)
            print(f"   Learned weights: {clf.weights_}")

            print("3. Computing individual Gram matrices (test)...")
            K_test_list = compute_individual_grams(Xte, self.X_full, **gram_kwargs)
            K_test_self_list = compute_individual_grams(Xte, Xte, **gram_kwargs)

            print("4. Predicting...")
            preds = clf.predict_from_grams(K_test_list, K_test_self_list)
        else:
            if kernel_func is not None:
                clf = classifier_cls(kernel_func=kernel_func, **kwargs)
            else:
                clf = classifier_cls(**kwargs)

            print("1. Fitting...")
            clf.fit(self.X_full, self.y_full)

            print("2. Predicting...")
            preds = clf.predict(Xte)

        self._write_predictions(preds, output_path)
        print(f"Prediction file exported locally to {output_path}")
        return preds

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

            X_tr, y_tr, _ = apply_augmentations(
                X_tr,
                y_tr,
                augmentation_config=self.augmentation_config,
                seed=self.seed,
            )

            if classifier_cls is MKLRidgeClassifier:
                from kernel_methods.kernels import compute_individual_grams

                mkl_kwargs, gram_kwargs = self._split_mkl_kwargs(kwargs)
                K_train_list = compute_individual_grams(X_tr, X_tr, **gram_kwargs)
                clf = MKLRidgeClassifier(**mkl_kwargs)
                clf.fit(K_train_list, y_tr)
                K_test_list = compute_individual_grams(X_va, X_tr, **gram_kwargs)
                K_test_self_list = compute_individual_grams(X_va, X_va, **gram_kwargs)
                preds = clf.predict_from_grams(K_test_list, K_test_self_list)
            else:
                if kernel_func is not None:
                    clf = classifier_cls(kernel_func=kernel_func, **kwargs)
                else:
                    clf = classifier_cls(**kwargs)
                clf.fit(X_tr, y_tr)
                preds = clf.predict(X_va)

            acc = np.mean(preds == y_va)
            fold_accs.append(acc)
            print(f"  Fold {fold + 1}/{k}: {acc:.4f}")

        mean_acc = float(np.mean(fold_accs))
        std_acc = float(np.std(fold_accs))
        print(f"{name} {k}-Fold CV: {mean_acc:.4f} ± {std_acc:.4f}")
        self.results[name] = mean_acc
        return mean_acc

    def _resolve_kernel(self, exp: Dict[str, Any]) -> Any:
        """Resolves a kernel function from an experiment config, supporting combinations."""
        return resolve_kernel(exp)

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
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Augment training data with horizontal flips before fitting.",
    )
    parser.add_argument(
        "--augment-crops",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Augment training data with random crops.",
    )
    parser.add_argument(
        "--augment-jitter",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Augment training data with color jitter (brightness/contrast).",
    )
    parser.add_argument(
        "--kfold",
        type=int,
        default=0,
        help="Number of folds for cross-validation (0 = use single 80/20 split).",
    )
    parser.add_argument(
        "--full-data",
        action="store_true",
        help="Fit one experiment on the full training set and export predictions for Xte.",
    )
    parser.add_argument(
        "--data-test",
        type=str,
        default="data/Xte.csv",
        help="Path to test features used with --full-data.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/Yte.csv",
        help="Output CSV path used with --full-data.",
    )

    args = parser.parse_args()

    try:
        experiments = load_experiment_configs(args.config, args.experiments)
        augmentation_config = resolve_shared_augmentation_config(
            experiments,
            flips_override=args.augment,
            crops_override=args.augment_crops,
            jitter_override=args.augment_jitter,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc))
        sys.exit(1)

    if not experiments:
        print(f"No experiments found in {args.config}")
        sys.exit(1)

    runner = ExperimentRunner(
        data_path_X=args.data_x,
        data_path_Y=args.data_y,
        augmentation_config=augmentation_config,
    )

    if args.full_data:
        if args.kfold > 1:
            print("--full-data cannot be combined with --kfold")
            sys.exit(1)

        expanded = []
        for exp in experiments:
            expanded.extend(runner._expand_sweep(exp))
        if len(expanded) != 1:
            print(
                "--full-data expects exactly one concrete experiment after sweep expansion. "
                "Provide a single config without a sweep or narrow the sweep first."
            )
            sys.exit(1)

        runner.train_full_and_predict(
            exp=expanded[0],
            data_test_path=args.data_test,
            output_path=args.output,
        )
        return

    runner.run_all(experiments, kfold=args.kfold)


if __name__ == "__main__":
    main()
