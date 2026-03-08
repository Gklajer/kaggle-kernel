# Kaggle Kernel Data Challenge

This repository implements machine learning kernel methods from scratch for an image classification Kaggle data challenge.

## Setup and Requirements

We use `uv` for minimal and reproducible dependency management. This solution complies with strict constraints restricting the use of external machine learning libraries.

1. **Install Dependencies**

   ```bash
   uv sync
   ```

1. **Kaggle Authentication**
   Ensure your Kaggle API token is appropriately configured at `~/.kaggle/kaggle.json`.

1. **Code Formatting and Linting**
   Install the pre-commit hooks to ensure automated linting (Python using Ruff and Markdown using mdformat) before every commit:

   ```bash
   uv run pre-commit install
   ```

## Data Management

Ensure the dataset structure mirrors the following in the `data/` directory before running: `Xtr.csv`, `Xte.csv`, `Ytr.csv`.

To download the required data directly via Kaggle CLI within the environment:

```bash
uv run kaggle competitions download -c data-challenge-kernel-methods-2025-2026 -p data/
cd data && unzip data-challenge-kernel-methods-2025-2026.zip && rm data-challenge-kernel-methods-2025-2026.zip && cd ..
```

## Submitting Solutions

The script generates the exact submission formatting with headers `Id` (1 to 2000) and `Prediction`.

To train the classification algorithm and produce `Yte.csv`, run the start script:

```bash
uv run start
```

To submit the generated solution directly to Kaggle via the CLI:

```bash
uv run kaggle competitions submit -c data-challenge-kernel-methods-2025-2026 -f Yte.csv -m "Message describing the submission logic"
```

## Running Tests

Ensure robust coverage. To run the full suite:

```bash
uv run pytest --cov=kernel_methods tests/
```

## Running Experiments

To iteratively solve and evaluate specific kernels locally without burning Kaggle submissions, use the `evaluate.py` script. Experiments are configured as separate `.yaml` files in the `configs/experiments/` directory.

To evaluate one or multiple specific experiments, you can either:

```bash
# Evaluate the default experiment (linear)
make evaluate

# Evaluate multiple specific experiments by name
make evaluate EXPS="linear rbf"

# Or natively via python
uv run python scripts/evaluate.py --experiments linear rbf
```

## Citation

```bibtex
@misc{data-challenge-kernel-methods-2025-2026,
    author = {Michael Arbel},
    title = {Data Challenge - Kernel methods (2025-2026)},
    year = {2026},
    howpublished = {\url{https://kaggle.com/competitions/data-challenge-kernel-methods-2025-2026}},
    note = {Kaggle}
}
```

## Running Experiments

To iteratively solve and evaluate the specific kernels, you can use the evaluation script with separate `.yaml` configuration files located in `configs/experiments/`.

To evaluate the default (linear) or specific experiments, use:

```bash
# Evaluate the default experiment (linear)
make evaluate

# Evaluate multiple specific experiments by name
make evaluate EXPS="linear rbf"

# Or directly through Python
uv run python scripts/evaluate.py --experiments linear rbf
```
