# Experiments Log

This file tracks the different kernel methods, hyperparameters, and their results.

| Date       | Method / Kernel       | Hyperparameters         | Val Accuracy | Kaggle Accuracy | Notes                                                                                 |
| :--------- | :-------------------- | :---------------------- | :----------- | :-------------- | :------------------------------------------------------------------------------------ |
|            |                       |                         |              |                 |                                                                                       |
| Date       | Method / Kernel       | Hyperparameters         | Val Accuracy | Kaggle Accuracy | Notes                                                                                 |
| :---       | :---                  | :---                    | :---         | :---            | :---                                                                                  |
| 2026-03-08 | Kernel Ridge (Linear) | lambda=0.1, scaled(0-1) | 0.1580       | -               | Baseline. Fails to separate complex 3072D image features directly.                    |
| 2026-03-08 | Kernel Ridge (RBF)    | lambda=0.1, sigma=5.0   | 0.0840       | -               | Worse than random. Sigma is highly uncalibrated for high dimensional distance (~512). |
