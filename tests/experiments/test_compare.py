"""Test: run comparison."""

from __future__ import annotations

from pathlib import Path

from skudio.core.ir import ComponentRef, Graph, Node
from skudio.execution.config import EvaluationConfig
from skudio.execution.result import Metrics, TrainingResult
from skudio.experiments.compare import compare_runs
from skudio.experiments.persist import save_run
from skudio.experiments.project import Project


def _graph(qualname: str = "sklearn.linear_model.LogisticRegression") -> Graph:
    node = Node(
        id="model",
        kind="estimator",
        component=ComponentRef(provider="sklearn", qualname=qualname),
    )
    return Graph(id="g", nodes=[node])


def _save(
    project: Project,
    run_id: str,
    *,
    task: str = "classification",
    status: str = "success",
    graph: Graph | None = None,
    **fields: object,
) -> None:
    metrics = fields.pop("metrics", None)
    result = TrainingResult(
        status=status,  # type: ignore[arg-type]
        metrics=metrics or Metrics(),  # type: ignore[arg-type]
        evaluation=EvaluationConfig(task=task),  # type: ignore[arg-type]
        **fields,  # type: ignore[arg-type]
    )
    save_run(project, graph=graph or _graph(), result=result, run_id=run_id)


def _project(tmp_path: Path) -> Project:
    return Project.create(tmp_path / "proj", name="demo")


def test_compares_one_task_and_picks_the_best_run(tmp_path: Path) -> None:
    """Test: only metrics that exist are reported and the best headline wins."""
    project = _project(tmp_path)
    _save(project, "20260101T000000Z-aaaa", metrics=Metrics(accuracy=0.80, f1=0.7))
    _save(project, "20260102T000000Z-bbbb", metrics=Metrics(accuracy=0.95, f1=0.9))

    comparison = compare_runs(project)

    assert comparison.task == "classification"
    assert comparison.metrics == ["accuracy", "f1"]
    assert comparison.headline == "accuracy"
    assert comparison.best_run_id == "20260102T000000Z-bbbb"
    assert [run.estimator for run in comparison.runs] == ["LogisticRegression"] * 2


def test_mixed_tasks_compare_the_latest_task_and_skip_the_rest(tmp_path: Path) -> None:
    """Test: classification and regression metrics are never mixed."""
    project = _project(tmp_path)
    _save(project, "20260101T000000Z-aaaa", metrics=Metrics(accuracy=0.9))
    _save(project, "20260102T000000Z-bbbb", task="regression", metrics=Metrics(r2=0.5, mae=2.0))

    comparison = compare_runs(project)

    assert comparison.task == "regression"
    assert [run.run_id for run in comparison.runs] == ["20260102T000000Z-bbbb"]
    assert comparison.skipped[0].run_id == "20260101T000000Z-aaaa"
    assert "differs" in comparison.skipped[0].reason


def test_explicit_task_overrides_the_default(tmp_path: Path) -> None:
    """Test: asking for a task compares that task even if it is not the latest."""
    project = _project(tmp_path)
    _save(project, "20260101T000000Z-aaaa", metrics=Metrics(accuracy=0.9))
    _save(project, "20260102T000000Z-bbbb", task="regression", metrics=Metrics(r2=0.5))

    comparison = compare_runs(project, task="classification")

    assert [run.run_id for run in comparison.runs] == ["20260101T000000Z-aaaa"]


def test_failed_runs_are_skipped(tmp_path: Path) -> None:
    """Test: a failed training run is reported, not compared."""
    project = _project(tmp_path)
    _save(project, "20260101T000000Z-aaaa", metrics=Metrics(accuracy=0.9))
    _save(project, "20260102T000000Z-bbbb", status="failed", error="boom")

    comparison = compare_runs(project)

    assert [run.run_id for run in comparison.runs] == ["20260101T000000Z-aaaa"]
    assert comparison.skipped[0].reason == "training failed"


def test_corrupt_run_does_not_hide_healthy_runs(tmp_path: Path) -> None:
    """Test: an unreadable run is skipped while the others still compare."""
    project = _project(tmp_path)
    _save(project, "20260101T000000Z-aaaa", metrics=Metrics(accuracy=0.9))
    _save(project, "20260102T000000Z-bbbb", metrics=Metrics(accuracy=0.8))
    (project.run_dir("20260102T000000Z-bbbb") / "result.json").write_text("{broken")

    comparison = compare_runs(project)

    assert [run.run_id for run in comparison.runs] == ["20260101T000000Z-aaaa"]
    assert comparison.skipped[0].reason.startswith("unreadable")


def test_unknown_run_id_is_skipped(tmp_path: Path) -> None:
    """Test: asking for a run that does not exist is reported."""
    project = _project(tmp_path)
    _save(project, "20260101T000000Z-aaaa", metrics=Metrics(accuracy=0.9))

    comparison = compare_runs(project, ["20260101T000000Z-aaaa", "missing"])

    assert [skip.run_id for skip in comparison.skipped] == ["missing"]


def test_runs_saved_before_evaluation_infer_their_task(tmp_path: Path) -> None:
    """Test: legacy results without an evaluation config are classified by their metrics."""
    project = _project(tmp_path)
    legacy = TrainingResult(status="success", metrics=Metrics(r2=0.4))
    save_run(project, graph=_graph(), result=legacy, run_id="20260101T000000Z-aaaa")

    assert compare_runs(project).task == "regression"


def test_different_datasets_are_flagged(tmp_path: Path) -> None:
    """Test: runs trained on different data are marked as not strictly comparable."""
    project = _project(tmp_path)
    _save(project, "20260101T000000Z-aaaa", metrics=Metrics(accuracy=0.9), dataset_hash="a")
    _save(project, "20260102T000000Z-bbbb", metrics=Metrics(accuracy=0.8), dataset_hash="b")

    assert compare_runs(project).mixed_datasets is True


def test_search_runs_are_named_after_their_estimator(tmp_path: Path) -> None:
    """Test: the estimator inside a search node names the run."""
    child = Graph(
        id="child",
        nodes=[
            Node(
                id="rf",
                kind="estimator",
                component=ComponentRef(
                    provider="sklearn",
                    qualname="sklearn.ensemble.RandomForestClassifier",
                ),
                params={},
            )
        ],
    )
    search = Node(
        id="search",
        kind="search",
        component=ComponentRef(
            provider="sklearn",
            qualname="sklearn.model_selection.GridSearchCV",
        ),
        children=child,
    )
    project = _project(tmp_path)
    _save(
        project,
        "20260101T000000Z-aaaa",
        graph=Graph(id="g", nodes=[search]),
        metrics=Metrics(accuracy=0.9),
    )

    assert compare_runs(project).runs[0].estimator == "RandomForestClassifier"


def test_has_model_reflects_the_saved_artifact(tmp_path: Path) -> None:
    """Test: a run without a persisted pipeline is flagged."""
    project = _project(tmp_path)
    _save(project, "20260101T000000Z-aaaa", metrics=Metrics(accuracy=0.9))
    result = TrainingResult(
        status="success",
        metrics=Metrics(accuracy=0.8),
        evaluation=EvaluationConfig(),
    )
    save_run(
        project,
        graph=_graph(),
        result=result,
        fitted_model={"fitted": True},
        run_id="20260102T000000Z-bbbb",
    )

    by_id = {run.run_id: run for run in compare_runs(project).runs}
    assert by_id["20260101T000000Z-aaaa"].has_model is False
    assert by_id["20260102T000000Z-bbbb"].has_model is True


def test_no_usable_runs_gives_an_empty_comparison(tmp_path: Path) -> None:
    """Test: an empty project yields no task and no runs."""
    comparison = compare_runs(_project(tmp_path))

    assert comparison.task is None and comparison.runs == []
