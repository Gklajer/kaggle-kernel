import argparse
import os

from scripts.evaluate import main as evaluate_main


def main() -> None:
    """Thin wrapper around the shared evaluator full-data submission mode."""
    parser = argparse.ArgumentParser(
        description="Train a config on full data and export Kaggle predictions"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiments/hog_scat_j3_ckn_cov_concat.yaml",
        help="Path to a YAML experiment config file.",
    )
    parser.add_argument(
        "--data-x",
        type=str,
        default=os.path.join("data", "Xtr.csv"),
        help="Path to training features (Xtr).",
    )
    parser.add_argument(
        "--data-y",
        type=str,
        default=os.path.join("data", "Ytr.csv"),
        help="Path to training labels (Ytr).",
    )
    parser.add_argument(
        "--data-test",
        type=str,
        default=os.path.join("data", "Xte.csv"),
        help="Path to test features (Xte).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join("data", "Yte.csv"),
        help="Path to the output CSV.",
    )
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override config-driven horizontal flip augmentation.",
    )
    parser.add_argument(
        "--augment-crops",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override config-driven crop augmentation.",
    )
    parser.add_argument(
        "--augment-jitter",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override config-driven color jitter augmentation.",
    )
    args = parser.parse_args()

    import sys

    forwarded = [
        "evaluate.py",
        "--config",
        args.config,
        "--data-x",
        args.data_x,
        "--data-y",
        args.data_y,
        "--data-test",
        args.data_test,
        "--output",
        args.output,
        "--full-data",
    ]
    if args.augment is not None:
        forwarded.append("--augment" if args.augment else "--no-augment")
    if args.augment_crops is not None:
        forwarded.append(
            "--augment-crops" if args.augment_crops else "--no-augment-crops"
        )
    if args.augment_jitter is not None:
        forwarded.append(
            "--augment-jitter" if args.augment_jitter else "--no-augment-jitter"
        )

    original_argv = sys.argv
    try:
        sys.argv = forwarded
        evaluate_main()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
