"""Smoke tests for classgraphic import surface and basic end-to-end viz."""

import pandas as pd
import pytest

import classgraphic  # noqa: F401


def test_package_version():
    assert classgraphic.__version__ == "0.9.2"


def test_essential_imports():
    from classgraphic.essential import (  # noqa: F401
        class_imbalance_table,
        classification_table,
        confusion_matrix_table,
        describe,
        feature_importance,
        missing,
        precision_recall,
        LogisticRegression,
        train_test_split,
    )
    from classgraphic.viz import roc


def test_missing_visualization():
    from classgraphic.essential import missing

    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [1, None, 3, None]})

    with pytest.warns(UserWarning):
        fig = missing(df)
    assert fig is not None
