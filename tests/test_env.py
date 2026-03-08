"""Unit tests to check the environment scaffolding and imports."""


def test_imports():
    """Verify built-ins and core data processing tools are functionally importable."""
    import numpy as np
    import pandas as pd
    import scipy

    assert np.__version__
    assert pd.__version__
    assert scipy.__version__
