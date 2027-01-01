"""Test: target and feature selection validation."""

from __future__ import annotations

import pandas as pd

from skudio.data.selection import SelectionReport, validate_selection


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "age": [20, 30, 40, 50, 60, 25, 35, 45, 55, 65, 22, 33],
        "fare": [1.5, 2.5, 1.0, 9.0, 4.5, 3.0, 2.0, 8.0, 7.5, 6.0, 5.0, 0.5],
        "label": ["a", "b"] * 6,
    })


def _codes(report: SelectionReport) -> list[str]:
    return [issue.code for issue in report.issues]


def test_clean_selection_has_no_issues() -> None:
    """Test: a sensible selection passes silently."""
    report = validate_selection(_frame(), "label", ["age", "fare"], "classification")

    assert report.ok and report.issues == []


def test_empty_features_are_an_error() -> None:
    """Test: training needs at least one feature."""
    report = validate_selection(_frame(), "label", [], "classification")

    assert not report.ok
    assert _codes(report) == ["selection.no_features"]


def test_unknown_columns_are_errors() -> None:
    """Test: features and targets must exist in the dataset."""
    report = validate_selection(_frame(), "label", ["age", "nope"], "classification")
    missing_target = validate_selection(_frame(), "nope", ["age"], "classification")

    assert "selection.unknown_feature" in _codes(report)
    assert _codes(missing_target) == ["selection.target_missing"]


def test_target_in_features_is_an_error() -> None:
    """Test: the target cannot also be a feature."""
    report = validate_selection(_frame(), "label", ["age", "label"], "classification")

    assert "selection.target_in_features" in _codes(report)
    assert not report.ok


def test_duplicate_features_are_counted_once() -> None:
    """Test: repeating a feature does not repeat its warnings."""
    df = _frame().assign(flat=1)

    report = validate_selection(df, "label", ["flat", "flat"], "classification")

    assert _codes(report).count("selection.constant_feature") == 1


def test_target_with_missing_values_is_an_error() -> None:
    """Test: rows with a missing target would fail in sklearn, so block them early."""
    df = _frame()
    df.loc[0, "label"] = None

    report = validate_selection(df, "label", ["age"], "classification")

    assert "selection.target_has_missing" in _codes(report)
    assert not report.ok


def test_all_missing_target_is_an_error() -> None:
    """Test: a target with no values stops validation of features."""
    df = _frame().assign(label=None)

    report = validate_selection(df, "label", ["age"], "classification")

    assert _codes(report) == ["selection.target_all_missing"]


def test_single_class_target_is_an_error() -> None:
    """Test: classification needs two classes."""
    df = _frame().assign(label="a")

    assert "selection.single_class" in _codes(
        validate_selection(df, "label", ["age"], "classification")
    )


def test_regression_needs_a_numeric_target() -> None:
    """Test: a text target is invalid for regression."""
    report = validate_selection(_frame(), "label", ["age"], "regression")

    assert "selection.target_not_numeric" in _codes(report)


def test_continuous_target_suggets_regression() -> None:
    """Test: many distinct numeric target values are flagged for classification."""
    df = pd.DataFrame({"x": range(40), "y": [value * 0.37 for value in range(40)]})

    report = validate_selection(df, "y", ["x"], "classification")

    assert "selection.target_looks_continuous" in _codes(report)
    assert report.ok


def test_constant_and_empty_features_are_warnings() -> None:
    """Test: features with no signal are flagged but do not block training."""
    df = _frame().assign(flat=1, blank=None)

    report = validate_selection(df, "label", ["age", "flat", "blank"], "classification")

    assert {"selection.constant_feature", "selection.empty_feature"} <= set(_codes(report))
    assert report.ok
    assert len(report.warnings()) == 2


def test_target_copy_is_flagged_as_leakage() -> None:
    """Test: a feature identical to the target is called out."""
    df = _frame().assign(leak=lambda frame: frame["label"])

    report = validate_selection(df, "label", ["age", "leak"], "classification")

    assert any(
        issue.code == "selection.target_copy" and issue.column == "leak"
        for issue in report.issues
    )


def test_near_perfect_correlation_is_flagged_for_regression() -> None:
    """Test: a numeric feature derived from a numeric target is flagged."""
    df = _frame().assign(price=lambda frame: frame["fare"] * 2.0)
    df = df.assign(derived=lambda frame: frame["price"] + 0.0001)

    report = validate_selection(df, "price", ["derived", "age"], "regression")

    flagged = [
        issue.column for issue in report.issues
        if issue.code == "selection.possible_leakage"
    ]
    assert flagged == ["derived"]


def test_datetime_feature_points_to_date_extraction() -> None:
    """Test: raw datetimes are flagged with the way to resolve them."""
    df = _frame().assign(when=pd.date_range("2026-01-01", periods=12))

    report = validate_selection(df, "label", ["age", "when"], "classification")

    issue = next(i for i in report.issues if i.code == "selection.datetime_feature")
    assert "Date Parts Extractor" in issue.message


def test_high_cardinality_text_is_flagged() -> None:
    """Test: identifier-like text columns are flagged before they explode one-hot encoding."""
    df = _frame().head(12).assign(code=[f"id-{index}" for index in range(12)])
    big = pd.concat([df] * 3, ignore_index=True)
    big["code"] = [f"id-{index}" for index in range(len(big))]

    report = validate_selection(big, "label", ["code"], "classification")

    assert "selection.high_cardinality_text" in _codes(report)


def test_few_rows_is_a_warning() -> None:
    """Test: tiny datasets are flagged but not blocked."""
    report = validate_selection(_frame().head(6), "label", ["age"], "classification")

    assert "selection.few_rows" in _codes(report)
    assert report.ok


def test_validation_does_not_modify_the_dataframe() -> None:
    """Test: warnings never rewrite the data."""
    df = _frame().assign(flat=1)
    before = df.copy(deep=True)

    validate_selection(df, "label", ["age", "flat"], "classification")

    pd.testing.assert_frame_equal(df, before)
