"""validate target and feature choices against a dataset before training."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict

from skudio.components import Task
from skudio.data.schema import infer_schema

_FEW_ROWS = 10
_HIGH_CARDINALITY = 20
_CONTINUOUS_TARGET_UNIQUE = 20
_LEAKAGE_CORRELATION = 0.999
_Add = Callable[..., None]


class SelectionIssue(BaseModel):
    """A problem with the chosen target or features, with a way to resolve it."""

    model_config = ConfigDict(extra="forbid")

    severity: Literal["error", "warning"]
    code: str
    column: str | None = None
    message: str


class SelectionReport(BaseModel):
    """All issues found in a selection; warnings never block training."""

    model_config = ConfigDict(extra="forbid")

    issues: list[SelectionIssue] = []

    @property
    def ok(self) -> bool:
        """True when no issue would stop training."""
        return not self.errors()

    def errors(self) -> list[SelectionIssue]:
        """Return the issues that block training."""
        return [issue for issue in self.issues if issue.severity == "error"]

    def warnings(self) -> list[SelectionIssue]:
        """Return the issues worth reviewing that do not block training."""
        return [issue for issue in self.issues if issue.severity == "warning"]


def validate_selection(
    df: pd.DataFrame, target: str, features: Sequence[str], task: Task
) -> SelectionReport:
    """Check a target/feature selection; the dataframe is never modified."""
    issues: list[SelectionIssue] = []

    def add(
        severity: Literal["error", "warning"],
        code: str,
        message: str,
        column: str | None = None,
    ) -> None:
        issues.append(
            SelectionIssue(
                severity=severity,
                code=f"selection.{code}",
                column=column,
                message=message,
            )
        )

    columns = {str(name) for name in df.columns}
    chosen = list(dict.fromkeys(features))

    if not chosen:
        add("error", "no_features", "Choose at least one feature column.")
    for name in chosen:
        if name not in columns:
            add("error", "unknown_feature", f"Feature {name!r} is not in the dataset.", name)
    if target not in columns:
        add("error", "target_missing", f"Target {target!r} is not in the dataset.", target)
        return SelectionReport(issues=issues)
    if target in chosen:
        add(
            "error",
            "target_in_features",
            f"Target {target!r} is also selected as a feature; remove it from the features.",
            target,
        )

    usable = [name for name in chosen if name in columns and name != target]
    target_series = df[target]
    if _check_target(target_series, target, task, add) and usable:
        roles = {col.name: col.role for col in infer_schema(df[usable]).columns}
        for name in usable:
            _check_feature(df[name], name, roles[name], target_series, add)

    if len(df) < _FEW_ROWS:
        add(
            "warning",
            "few_rows",
            f"Only {len(df)} rows; metrics from so little data will be unreliable.",
        )
    return SelectionReport(issues=issues)


def _check_target(series: pd.Series, name: str, task: Task, add: _Add) -> bool:
    """Report target problems; return False when feature checks would be meaningless."""
    missing = int(series.isna().sum())
    if missing == len(series):
        add("error", "target_all_missing", f"Target {name!r} has no values.", name)
        return False
    if missing:
        add(
            "error",
            "target_has_missing",
            f"Target {name!r} has {missing} missing value(s); drop or fill those rows first.",
            name,
        )

    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    unique = int(series.nunique(dropna=True))
    if task == "regression" and not numeric:
        add(
            "error",
            "target_not_numeric",
            f"Regression needs a numeric target, but {name!r} is {series.dtype}.",
            name,
        )
    if task == "classification":
        if unique < 2:
            add(
                "error",
                "single_class",
                f"Target {name!r} has a single class; classification needs at least two.",
                name,
            )
        elif numeric and unique > _CONTINUOUS_TARGET_UNIQUE:
            add(
                "warning",
                "target_looks_continuous",
                f"Target {name!r} has {unique} distinct numeric values; "
                "consider the regression task.",
                name,
            )
    return True


def _check_feature(  # type: ignore[no-untyped-def]
    series: pd.Series, name: str, role: str, target: pd.Series, add
) -> None:
    unique = int(series.nunique(dropna=True))
    if series.isna().all():
        add("warning", "empty_feature", f"Feature {name!r} has no values; remove it.", name)
        return
    if unique <= 1:
        add(
            "warning",
            "constant_feature",
            f"Feature {name!r} is constant and carries no signal; remove it.",
            name,
        )
    if role == "datetime":
        add(
            "warning",
            "datetime_feature",
            f"Feature {name!r} is a datetime; extract numeric parts with the "
            "Date Parts Extractor before training.",
            name,
        )
    if role == "text" and unique >= _HIGH_CARDINALITY:
        add(
            "warning",
            "high_cardinality_text",
            f"Feature {name!r} has {unique} distinct text values; one-hot encoding it will "
            "create very many columns. Consider dropping it if it is an identifier.",
            name,
        )

    if series.equals(target):
        add(
            "warning",
            "target_copy",
            f"Feature {name!r} is identical to the target, which is almost certainly leakage.",
            name,
        )
    elif _is_numeric(series) and _is_numeric(target) and unique > 1:
        correlation = series.corr(target)
        if pd.notna(correlation) and abs(correlation) >= _LEAKAGE_CORRELATION:
            add(
                "warning",
                "possible_leakage",
                f"Feature {name!r} is almost perfectly correlated with the target "
                f"(r={correlation:.4f}); check that it is not derived from it.",
                name,
            )


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
