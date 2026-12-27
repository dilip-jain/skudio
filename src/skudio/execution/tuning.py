"""Summarise hyperparameter search runs for persistence."""

from __future__ import annotations

import math
from typing import Any

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from skudio.execution.result import SearchCandidate, SearchSummary

MAX_REPORTED_CANDIDATES = 20


def summarize_search(model: Any) -> SearchSummary | None:
    """Return a bounded summary of a fitted search estimator, or None for any other model."""
    searched = isinstance(model, (GridSearchCV, RandomizedSearchCV))
    if not searched or not hasattr(model, "cv_results_"):
        return None

    results = model.cv_results_
    ranks = [int(rank) for rank in results["rank_test_score"]]
    order = sorted(range(len(ranks)), key=ranks.__getitem__)[:MAX_REPORTED_CANDIDATES]
    candidates = [
        SearchCandidate(
            rank=ranks[i],
            params=_native_params(results["params"][i]),
            mean_score=_finite(results["mean_test_score"][i]),
            std_score=_finite(results["std_test_score"][i]),
        )
        for i in order
    ]
    return SearchSummary(
        strategy="randomized" if isinstance(model, RandomizedSearchCV) else "grid",
        best_params=_native_params(model.best_params_),
        best_score=_finite(model.best_score_),
        n_candidates=len(ranks),
        candidates=candidates,
    )


def _native_params(params: dict[str, Any]) -> dict[str, Any]:
    return {str(name): _native(value) for name, value in params.items()}


def _native(value: Any) -> Any:
    """Convert numpy scalars, as sampled by scipy, to JSON-friendly Python values."""
    return value.item() if hasattr(value, "item") else value


def _finite(value: Any) -> float | None:
    """Map NaN, which JSON cannot round-trip, to None."""
    number = float(value)
    return None if math.isnan(number) else number
