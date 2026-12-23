"""Tests for evaluation configuration."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from skudio.execution.config import EvaluationConfig


def test_regression_cv_gets_r2_scoring() -> None:
    """Test: regression CV defaults to r2 scoring."""
    config = EvaluationConfig(task="regression", cv=3)

    assert config.scoring == "r2"


def test_classification_rejects_r2_scoring() -> None:
    """Test: classification cannot use regression scoring."""
    with pytest.raises(ValidationError):
        EvaluationConfig(task="classification", scoring="r2")


def test_invalid_test_size_is_rejected() -> None:
    """Test: test size must be a proper fraction."""
    with pytest.raises(ValidationError):
        EvaluationConfig(test_size=1.0)
