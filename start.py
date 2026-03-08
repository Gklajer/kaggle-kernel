"""
Main script for Kaggle Challenge submission generation.
Must reproduce your submission and save it in Yte.csv.
"""

import os

import numpy as np
import pandas as pd


# Update logic to reflect the final evaluation script requirement.
def main() -> None:
    """Run preprocessing, training, classification, and output format writing."""
    print("Loading datasets...")
    # NOTE: You must place the .csv files in the 'data' directory or symlink them.
    Xtr_path = os.path.join("data", "Xtr.csv")
    Ytr_path = os.path.join("data", "Ytr.csv")
    Xte_path = os.path.join("data", "Xte.csv")

    try:
        # Limit to 3072 dims according to the readme specifications
        _Xtr = np.array(
            pd.read_csv(Xtr_path, header=None, sep=",", usecols=range(3072))
        )
        Xte = np.array(pd.read_csv(Xte_path, header=None, sep=",", usecols=range(3072)))
        _Ytr = np.array(pd.read_csv(Ytr_path, sep=",", usecols=[1])).squeeze()
        print("Data loaded successfully.")
    except FileNotFoundError as e:
        print(f"Error loading files: {str(e)}")
        print("Ensure Xtr.csv, Xte.csv, and Ytr.csv exist inside the 'data' folder.")
        return

    # TODO: Define and initialize your algorithm/classifier.
    # classifier = KernelClassifier(...)

    # print("Training classifier...")
    # classifier.fit(Xtr, Ytr)

    # print("Predicting...")
    # Yte = classifier.predict(Xte)

    # DUMMY implementation for initial testing purposes predicting only '0'
    Yte = np.zeros(Xte.shape[0], dtype=int)

    # Output generation matching Yte prediction constraint format
    results_dict = {"Prediction": Yte}
    dataframe = pd.DataFrame(results_dict)
    dataframe.index += 1  # 1-indexed Id rule

    out_file = "Yte.csv"
    dataframe.to_csv(out_file, index_label="Id")
    print(f"Prediction file exported locally to {out_file}")


if __name__ == "__main__":
    main()
