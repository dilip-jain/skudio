"""Test: hyperparameter search runs end to end."""

from __future__ import annotations

from pathlib import Path

import pytest

from skudio.core.ir import (
    ChoiceSpace,
    ComponentRef,
    DistributionSpace,
    Graph,
    LiteralValue,
    Node,
    SearchSpace,
)
from skudio.execution.config import EvaluationConfig
from skudio.execution.result import TrainingResult
from skudio.execution.train import train_supervised
from skudio.experiments.persist import load_run
from skudio.experiments.project import Project

pytest.importorskip("sklearn")


def _iris_csv(tmp_path: Path) -> Path:
    from sklearn.datasets import load_iris  # pylint: disable=import-outside-toplevel

    frame = load_iris(as_frame=True).frame
    frame.columns = [c.replace(" (cm)", "").replace(" ", "_") for c in frame.columns]
    csv = tmp_path / "iris.csv"
    frame.to_csv(csv, index=False)
    return csv


def _search_graph(qualname: str, space: SearchSpace, **params: object) -> Graph:
    child = Node(
        id="lr",
        kind="estimator",
        component=ComponentRef(
            provider="sklearn", qualname="sklearn.linear_model.LogisticRegression"
        ),
        params={"C": space, "max_iter": LiteralValue(value=500)},
    )
    search = Node(
        id="search",
        kind="search",
        component=ComponentRef(provider="sklearn", qualname=qualname),
        params={
            "cv": LiteralValue(value=3),
            **{name: LiteralValue(value=value) for name, value in params.items()},
        },
        children=Graph(id="search_child", nodes=[child]),
    )
    return Graph(id="g", name="search", nodes=[search])


def test_grid_search_run_records_summary(tmp_path: Path) -> None:
    """Test: a grid search run reports every candidate and the best parameters."""
    graph = _search_graph(
        "sklearn.model_selection.GridSearchCV",
        SearchSpace(space=ChoiceSpace(choices=[0.1, 1.0, 10.0])),
    )
    result = train_supervised(graph, str(_iris_csv(tmp_path)), target="target")

    assert result.status == "success", result.error
    assert result.search is not None
    assert result.search.strategy == "grid"
    assert result.search.n_candidates == 3
    assert result.search.best_params["C"] in (0.1, 1.0, 10.0)
    assert result.search.candidates[0].rank == 1
    assert result.metrics.accuracy is not None


def test_randomized_search_run_records_summary(tmp_path: Path) -> None:
    """Test: a randomized search run samples n_iter candidates."""
    graph = _search_graph(
        "sklearn.model_selection.RandomizedSearchCV",
        SearchSpace(space=DistributionSpace(dist="loguniform", low=0.01, high=10)),
        n_iter=4,
        random_state=0,
    )
    result = train_supervised(graph, str(_iris_csv(tmp_path)), target="target")

    assert result.status == "success", result.error
    assert result.search is not None
    assert result.search.strategy == "randomized"
    assert result.search.n_candidates == 4
    assert 0.01 <= result.search.best_params["C"] <= 10
    assert TrainingResult.model_validate_json(result.model_dump_json()).search == result.search


def test_search_summary_is_persisted_with_the_run(tmp_path: Path) -> None:
    """Test: the saved run reloads the same search summary."""
    graph = _search_graph(
        "sklearn.model_selection.GridSearchCV",
        SearchSpace(space=ChoiceSpace(choices=[0.1, 1.0])),
    )
    project_dir = tmp_path / "proj"
    result = train_supervised(
        graph, str(_iris_csv(tmp_path)), target="target", save_to_project_dir=str(project_dir)
    )

    assert result.run_id is not None
    reloaded = load_run(Project.open(project_dir), result.run_id)
    assert reloaded.search == result.search


def test_search_over_budget_fails_before_fitting(tmp_path: Path) -> None:
    """Test: a search above max_search_fits is rejected with a clear error."""
    graph = _search_graph(
        "sklearn.model_selection.GridSearchCV",
        SearchSpace(space=ChoiceSpace(choices=[0.1, 1.0, 10.0])),
    )

    result = train_supervised(
        graph,
        str(_iris_csv(tmp_path)),
        target="target",
        evaluation=EvaluationConfig(max_search_fits=5),
    )

    assert result.status == "failed"
    assert result.error is not None and "9 model fits" in result.error
    assert result.search is None


def test_raising_the_budget_lets_the_search_run(tmp_path: Path) -> None:
    """Test: the same search succeeds once the limit covers its fits."""
    graph = _search_graph(
        "sklearn.model_selection.GridSearchCV",
        SearchSpace(space=ChoiceSpace(choices=[0.1, 1.0, 10.0])),
    )

    result = train_supervised(
        graph,
        str(_iris_csv(tmp_path)),
        target="target",
        evaluation=EvaluationConfig(max_search_fits=9),
    )

    assert result.status == "success", result.error
