import os

import pandas as pd
import yaml

from kernel_methods.classifiers import KernelRidgeClassifier
from kernel_methods.data import augment_with_flips, load_features, load_labels
from kernel_methods.kernels import color_hog_polynomial_kernel


def main() -> None:
    """Run preprocessing, training, classification, and output format writing."""
    print("Loading datasets...")
    Xtr_path = os.path.join("data", "Xtr.csv")
    Ytr_path = os.path.join("data", "Ytr.csv")
    Xte_path = os.path.join("data", "Xte.csv")

    try:
        Xtr = load_features(Xtr_path)
        Xte = load_features(Xte_path)
        Ytr = load_labels(Ytr_path)
        print("Data loaded successfully.")
    except FileNotFoundError as e:
        print(f"Error loading files: {str(e)}")
        print("Ensure Xtr.csv, Xte.csv, and Ytr.csv exist inside the 'data' folder.")
        return

    # Augment training data with horizontal flips before fitting
    Xtr, Ytr = augment_with_flips(Xtr, Ytr)
    print(f"Training set after augmentation: {Xtr.shape}")

    # Load kwargs for best performing model
    config_path = "configs/experiments/color_hog_polynomial.yaml"
    print(f"Loading config from {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Initialize classifier with cosine kernel normalization
    kwargs = config.get("kwargs", {})

    print(
        "Initializing KernelRidgeClassifier with color_hog_polynomial_kernel (normalized)"
    )
    classifier = KernelRidgeClassifier(
        kernel_func=color_hog_polynomial_kernel,
        normalize_kernel=True,
        **kwargs,
    )

    print(f"Training classifier with config: {kwargs}")
    classifier.fit(Xtr, Ytr)

    print("Predicting on Xte...")
    Yte = classifier.predict(Xte)

    # Output generation matching Yte prediction constraint format
    results_dict = {"Prediction": Yte}
    dataframe = pd.DataFrame(results_dict)
    dataframe.index += 1  # 1-indexed Id rule

    out_file = os.path.join("data", "Yte.csv")
    dataframe.to_csv(out_file, index_label="Id")
    print(f"Prediction file exported locally to {out_file}")


if __name__ == "__main__":
    main()
