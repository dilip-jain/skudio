"""Test search summaries."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from skudio.core.ir import ChoiceSpace, ComponentRef, Graph, LiteralValue, Node, SearchSpace
from skudio.execution.tuning import MAX_REPORTED_CANDIDATES, search_fit_count, summarize_search


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(0)
    return rng.rand(40, 3), np.array([0, 1] * 20)


def _search_graph(qualname: str, choices: int, **params: object) -> Graph:
    space = ChoiceSpace(choices=[float(i + 1) for i in range(choices)])
    child = Node(
        id="lr",
        kind="estimator",
        component=ComponentRef(
            provider="sklearn", qualname="sklearn.linear_model.LogisticRegression"
        ),
        params={"C": SearchSpace(space=space)},
    )
    search = Node(
        id="search",
        kind="search",
        component=ComponentRef(provider="sklearn", qualname=qualname),
        params={name: LiteralValue(value=value) for name, value in params.items()},
        children=Graph(id="search_child", nodes=[child]),
    )
    return Graph(id="g", nodes=[search])


GRID = "sklearn.model_selection.GridSearchCV"
RANDOMIZED = "sklearn.model_selection.RandomizedSearchCV"


def test_plain_estimator_has_no_summary() -> None:
    """Test: models that are not searches are not summarised."""
    x, y = _data()
    assert summarize_search(LogisticRegression().fit(x, y)) is None


def test_unfitted_search_has_no_summary() -> None:
    """Test: a search that was never fitted is not summarised."""
    assert summarize_search(GridSearchCV(LogisticRegression(), {"C": [1.0]})) is None


def test_grid_summary_ranks_candidates() -> None:
    """Test: candidates are ordered best first and the best parameters are reported."""
    x, y = _data()
    search = GridSearchCV(LogisticRegression(), {"C": [0.01, 1.0, 100.0]}, cv=3).fit(x, y)
    summary = summarize_search(search)

    assert summary is not None
    assert summary.strategy == "grid"
    assert summary.n_candidates == 3
    assert [candidate.rank for candidate in summary.candidates] == sorted(
        candidate.rank for candidate in summary.candidates
    )
    assert summary.candidates[0].params == summary.best_params


def test_candidate_list_is_bounded() -> None:
    """Test: large searches report a capped list but the true candidate count."""
    x, y = _data()
    grid = {"C": [0.01 * (index + 1) for index in range(MAX_REPORTED_CANDIDATES + 5)]}
    summary = summarize_search(GridSearchCV(LogisticRegression(), grid, cv=2).fit(x, y))

    assert summary is not None
    assert summary.n_candidates == MAX_REPORTED_CANDIDATES + 5
    assert len(summary.candidates) == MAX_REPORTED_CANDIDATES


def test_randomized_summary_uses_native_values() -> None:
    """Test: sampled numpy values are stored as plain Python and survive JSON."""
    from scipy import stats

    x, y = _data()
    search = RandomizedSearchCV(
        LogisticRegression(),
        {"C": stats.loguniform(0.01, 10), "max_iter": stats.randint(50, 200)},
        n_iter=3,
        cv=2,
        random_state=0,
    ).fit(x, y)

    summary = summarize_search(search)

    assert summary is not None
    assert summary.strategy == "randomized"
    assert type(summary.best_params["max_iter"]) is int
    assert type(summary.best_params["C"]) is float
    assert type(summary).model_validate_json(summary.model_dump_json()) == summary


@pytest.mark.filterwarnings("ignore")
def test_failed_candidate_scores_become_none() -> None:
    """Test: NaN scores from failed fits are stored as None."""
    x, y = _data()
    search = GridSearchCV(LogisticRegression(), {"C": [-1.0, 1.0]}, cv=2, error_score=np.nan)
    search.fit(x, y)

    summary = summarize_search(search)

    assert summary is not None
    failed = [candidate for candidate in summary.candidates if candidate.params["C"] == -1.0]
    assert failed[0].mean_score is None
    assert summary.best_params == {"C": 1.0}


def test_grid_fit_count_is_candidates_times_folds() -> None:
    """Test: a grid search costs every candidate once per fold."""
    assert search_fit_count(_search_graph(GRID, 3, cv=4)) == 12


def test_randomized_fit_count_uses_n_iter() -> None:
    """Test: a randomized search costs n_iter candidates per fold."""
    assert search_fit_count(_search_graph(RANDOMIZED, 9, n_iter=4, cv=3)) == 12


def test_fit_count_falls_back_to_sklearn_defaults() -> None:
    """Test: an unset cv is 5 folds and an unset n_iter is 10 candidates."""
    assert search_fit_count(_search_graph(GRID, 3)) == 15
    assert search_fit_count(_search_graph(RANDOMIZED, 3)) == 50


def test_fit_count_is_none_without_a_search() -> None:
    """Test: a graph with no search node has no search budget."""
    assert search_fit_count(Graph(id="g", nodes=[])) is None


def test_fit_count_is_none_when_folds_are_not_an_integer() -> None:
    """Test: a non-integer cv cannot be sized, so it is not budgeted."""
    assert search_fit_count(_search_graph(GRID, 3, cv="stratified")) is None
