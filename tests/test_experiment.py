"""Tests for shared experiment registry and augmentation resolution."""

import numpy as np
import pytest

from kernel_methods.experiment import resolve_shared_augmentation_config
from scripts.evaluate import ExperimentRunner


def test_resolve_shared_augmentation_config_reads_experiment_config():
    """Single-experiment runs should inherit augmentation from YAML."""
    experiments = [{"augmentation": {"flips": True, "crops": False, "jitter": False}}]

    resolved = resolve_shared_augmentation_config(experiments)

    assert resolved["flips"] is True
    assert resolved["crops"] is False
    assert resolved["jitter"] is False


def test_resolve_shared_augmentation_config_applies_overrides():
    """CLI overrides should win over config defaults."""
    experiments = [{"augmentation": {"flips": True, "crops": False, "jitter": False}}]

    resolved = resolve_shared_augmentation_config(
        experiments,
        flips_override=False,
        crops_override=True,
    )

    assert resolved["flips"] is False
    assert resolved["crops"] is True


def test_resolve_shared_augmentation_config_rejects_mixed_experiments():
    """A shared runner should not silently mix incompatible augmentation policies."""
    experiments = [
        {"augmentation": {"flips": True}},
        {"augmentation": {"flips": False}},
    ]

    with pytest.raises(ValueError):
        resolve_shared_augmentation_config(experiments)


def test_resolve_shared_augmentation_config_mixup_propagated():
    """Mixup settings defined in experiment YAML should be propagated."""
    experiments = [
        {
            "augmentation": {
                "flips": True,
                "mixup": {"enabled": True, "n_mixes": 2, "alpha": 0.3},
            }
        }
    ]
    resolved = resolve_shared_augmentation_config(experiments)
    assert resolved["flips"] is True
    assert isinstance(resolved["mixup"], dict)
    assert resolved["mixup"]["n_mixes"] == 2
    assert resolved["mixup"]["alpha"] == 0.3


def test_experiment_runner_full_data_prediction_export(tmp_path):
    """Full-data mode should write a Kaggle-style prediction file."""
    X_train = np.zeros((4, 3072))
    X_train[:, :2] = np.array([[2.0, 0.0], [1.5, 0.2], [-2.0, 0.0], [-1.5, -0.2]])
    y_train = np.array([1, 1, 0, 0])
    X_test = np.zeros((2, 3072))
    X_test[:, :2] = np.array([[1.0, 0.1], [-1.0, -0.1]])

    train_x = tmp_path / "Xtr.csv"
    train_y = tmp_path / "Ytr.csv"
    test_x = tmp_path / "Xte.csv"
    output = tmp_path / "Yte.csv"

    np.savetxt(train_x, X_train, delimiter=",")
    np.savetxt(test_x, X_test, delimiter=",")
    with open(train_y, "w") as handle:
        handle.write("Id,Prediction\n")
        for index, label in enumerate(y_train, start=1):
            handle.write(f"{index},{label}\n")

    runner = ExperimentRunner(
        data_path_X=str(train_x),
        data_path_Y=str(train_y),
        augmentation_config={},
    )
    exp = {
        "name": "linear test",
        "kernel_func": "linear_kernel",
        "classifier": "ridge",
        "kwargs": {"lambda_reg": 1e-3},
    }

    preds = runner.train_full_and_predict(exp, str(test_x), str(output))

    assert preds.shape == (2,)
    lines = output.read_text().strip().splitlines()
    assert lines[0] == "Id,Prediction"
    assert lines[1].startswith("1,")
    assert lines[2].startswith("2,")


def test_experiment_runner_kfold_with_mixup_augmentation(tmp_path):
    """k-fold CV with mixup augmentation should run without errors."""
    X_train = np.zeros((10, 3072))
    X_train[:5, 0] = 2.0
    X_train[5:, 0] = -2.0
    y_train = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])

    train_x = tmp_path / "Xtr.csv"
    train_y = tmp_path / "Ytr.csv"

    np.savetxt(train_x, X_train, delimiter=",")
    with open(train_y, "w") as handle:
        handle.write("Id,Prediction\n")
        for index, label in enumerate(y_train, start=1):
            handle.write(f"{index},{label}\n")

    from kernel_methods.kernels import linear_kernel
    from kernel_methods.classifiers import KernelRidgeClassifier

    runner = ExperimentRunner(
        data_path_X=str(train_x),
        data_path_Y=str(train_y),
        augmentation_config={"mixup": {"enabled": True, "n_mixes": 1, "alpha": 0.2}},
    )
    runner.load_and_split_data()
    acc = runner.run_kfold_experiment(
        name="test kfold mixup",
        kernel_func=linear_kernel,
        kwargs={"lambda_reg": 1e-3},
        classifier_cls=KernelRidgeClassifier,
        k=2,
    )
    assert 0.0 <= acc <= 1.0
