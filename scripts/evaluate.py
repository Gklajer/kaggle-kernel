import argparse
import pathlib
import sys
from typing import Any, Callable, Dict, List

import numpy as np
import yaml

from kernel_methods.classifiers import KernelRidgeClassifier
from kernel_methods.data import load_features, load_labels
from kernel_methods.kernels import (
    color_hog_polynomial_kernel,
    hog_chi2_kernel,
    hog_intersection_kernel,
    hog_polynomial_kernel,
    hog_rbf_kernel,
    linear_kernel,
    patch_matching_rbf_kernel,
    patch_polynomial_kernel,
    patch_rbf_kernel,
    rbf_kernel,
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
}


class ExperimentRunner:
    """Class-based runner to manage and execute modular kernel experiments seamlessly."""

    def __init__(
        self,
        data_path_X: str,
        data_path_Y: str,
        split_ratio: float = 0.8,
        seed: int = 42,
    ):
        self.data_path_X = data_path_X
        self.data_path_Y = data_path_Y
        self.split_ratio = split_ratio
        self.seed = seed
        self.X_train = None
        self.X_val = None
        self.y_train = None
        self.y_val = None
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

        self.X_train, self.y_train = Xtr[train_idx], Ytr[train_idx]
        self.X_val, self.y_val = Xtr[val_idx], Ytr[val_idx]
        print(
            f"Data Split -> Train: {self.X_train.shape}, Validation: {self.X_val.shape}"
        )

    def run_experiment(
        self, name: str, kernel_func: Callable, kwargs: Dict[str, Any]
    ) -> float:
        """Runs a single experiment with the specified kernel and hyperparameters."""
        print(f"\n--- Running Experiment: {name} ---")
        clf = KernelRidgeClassifier(kernel_func=kernel_func, **kwargs)

        print("1. Fitting...")
        clf.fit(self.X_train, self.y_train)

        print("2. Predicting...")
        preds = clf.predict(self.X_val)
        acc = np.mean(preds == self.y_val)
        print(f"{name} Local Validation Accuracy: {acc:.4f}")

        self.results[name] = acc
        return acc

    def _resolve_kernel(self, exp: Dict[str, Any]) -> Any:
        """Resolves a kernel function from an experiment config, supporting combinations."""
        k_name = exp.get("kernel_func")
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

    def run_all(self, experiments: List[Dict[str, Any]]) -> None:
        """Executes a list of experiments sequentially."""
        if self.X_train is None:
            self.load_and_split_data()

        for exp in experiments:
            kernel_func, err = self._resolve_kernel(exp)
            if err:
                print(f"Skipping {exp.get('name')}: {err}")
                continue

            self.run_experiment(
                name=exp["name"],
                kernel_func=kernel_func,
                kwargs=exp.get("kwargs", {}),
            )

        print("\n=== Final Results Summary ===")
        # Sort by accuracy descending
        for name, acc in sorted(self.results.items(), key=lambda x: x[1], reverse=True):
            print(f"{name:<30}: {acc:.4f}")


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

    runner = ExperimentRunner(data_path_X=args.data_x, data_path_Y=args.data_y)

    runner.run_all(experiments)


if __name__ == "__main__":
    main()
