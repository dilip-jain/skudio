"""Summarise hyperparameter search runs for persistence."""

from __future__ import annotations

import math
from typing import Any

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from skudio.core.ir.graph import Graph
from skudio.core.ir.nodes import Node
from skudio.core.ir.params import LiteralValue
from skudio.core.search import SearchLoweringError, finite_search_grid, is_randomized
from skudio.execution.result import SearchCandidate, SearchSummary

MAX_REPORTED_CANDIDATES = 20
# sklearn defaults, used when the search node does not set them.
DEFAULT_CV = 5
DEFAULT_N_ITER = 10


def search_fit_count(graph: Graph) -> int | None:
    """Return candidates x cv folds for the graph's search node, or None if absent or unsizable."""
    node = next((n for n in graph.nodes if n.kind == "search"), None)
    if node is None or node.component is None or node.children is None:
        return None

    folds = _literal_int(node, "cv", DEFAULT_CV)
    candidates = _candidate_count(node)
    if folds is None or candidates is None:
        return None
    return candidates * folds


def _candidate_count(node: Node) -> int | None:
    assert node.component is not None and node.children is not None
    if is_randomized(node.component.qualname):
        return _literal_int(node, "n_iter", DEFAULT_N_ITER)

    explicit = node.params.get("param_grid")
    try:
        grid = explicit.value if isinstance(explicit, LiteralValue) else finite_search_grid(
            node.children
        )
    except SearchLoweringError:
        return None
    if not isinstance(grid, dict) or not all(isinstance(v, (list, tuple)) for v in grid.values()):
        return None
    return math.prod(len(values) for values in grid.values())


def _literal_int(node: Node, name: str, default: int) -> int | None:
    value = node.params.get(name)
    if value is None:
        return default
    if isinstance(value, LiteralValue) and isinstance(value.value, int):
        return value.value
    return None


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
