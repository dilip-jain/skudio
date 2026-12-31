"""Compare saved runs without mixing incompatible tasks or metrics."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from skudio.components import Task
from skudio.core.errors import SkudioError
from skudio.core.ir.graph import Graph
from skudio.execution.result import TrainingResult
from skudio.experiments.persist import list_runs, load_run
from skudio.experiments.project import Project

_TASK_METRICS: dict[Task, tuple[str, ...]] = {
    "classification": ("accuracy", "f1", "precision", "recall"),
    "regression": ("r2", "mae", "rmse"),
}
# Both headline metrics are higher-is-better.
_HEADLINE: dict[Task, str] = {"classification": "accuracy", "regression": "r2"}


class ComparedRun(BaseModel):
    """One successful run, reduced to the fields that are comparable."""
    model_config = ConfigDict(extra="forbid")

    run_id: str
    estimator: str
    metrics: dict[str, float]
    duration_seconds: float
    dataset_hash: str = ""
    has_model: bool = False


class SkippedRun(BaseModel):
    """A run left out of the comparison, and why."""
    model_config = ConfigDict(extra="forbid")

    run_id: str
    reason: str


class RunComparison(BaseModel):
    """Runs of a single task, side by side."""
    model_config = ConfigDict(extra="forbid")

    task: Task | None = None
    metrics: list[str] = []
    headline: str | None = None
    best_run_id: str | None = None
    mixed_datasets: bool = False
    runs: list[ComparedRun] = []
    skipped: list[SkippedRun] = []


def compare_runs(
    project: Project, run_ids: Sequence[str] | None = None, *, task: Task | None = None
) -> RunComparison:
    """Compare runs of one task; `task` defaults to the task of the most recent usable run."""
    skipped: list[SkippedRun] = []
    usable: list[tuple[str, Graph, TrainingResult, Task]] = []

    for run_id in dict.fromkeys(list_runs(project) if run_ids is None else run_ids):
        try:
            graph, result = load_run(project, run_id)
        except (OSError, ValueError, SkudioError) as exc:
            skipped.append(SkippedRun(run_id=run_id, reason=f"unreadable: {type(exc).__name__}"))
            continue

        if result.status != "success":
            skipped.append(SkippedRun(run_id=run_id, reason="training failed"))
            continue

        run_task = _task_of(result)
        if run_task is None:
            skipped.append(SkippedRun(run_id=run_id, reason="task could not be determined"))
            continue

        usable.append((run_id, graph, result, run_task))

    if not usable:
        return RunComparison(skipped=skipped)

    compared_task = task or usable[-1][3]
    runs: list[ComparedRun] = []
    for run_id, graph, result, run_task in usable:
        if run_task != compared_task:
            skipped.append(
                SkippedRun(
                    run_id=run_id,
                    reason=f"task {run_task} differs from compared task {compared_task}",
                )
            )
            continue

        runs.append(
            ComparedRun(
                run_id=run_id,
                estimator=_estimator_name(graph),
                metrics={
                    name: float(value)
                    for name in _TASK_METRICS[compared_task]
                    if (value := getattr(result.metrics, name, None)) is not None
                },
                duration_seconds=result.duration_seconds,
                dataset_hash=result.dataset_hash,
                has_model=(project.run_dir(run_id) / "pipeline.joblib").is_file(),
            )
        )

    headline = _HEADLINE[compared_task]
    scored = [run for run in runs if headline in run.metrics]
    return RunComparison(
        task=compared_task,
        metrics=[
            name
            for name in _TASK_METRICS[compared_task]
            if any(name in run.metrics for run in runs)
        ],
        headline=headline,
        best_run_id=max(scored, key=lambda run: run.metrics[headline]).run_id if scored else None,
        mixed_datasets=len({run.dataset_hash for run in runs if run.dataset_hash}) > 1,
        runs=runs,
        skipped=skipped,
    )


def _task_of(result: TrainingResult) -> Task | None:
    """Read the task from the saved evaluation, or infer it for runs saved before it existed."""
    if result.evaluation is not None:
        return result.evaluation.task
    if result.metrics.accuracy is not None:
        return "classification"
    if result.metrics.r2 is not None:
        return "regression"
    return None


def _estimator_name(graph: Graph) -> str:
    """Name the first estimator, looking inside search and pipeline children."""
    for node in graph.nodes:
        if node.kind == "estimator" and node.component is not None:
            return node.component.qualname.rsplit(".", 1)[-1]
        if node.children is not None:
            name = _estimator_name(node.children)
            if name != "pipeline":
                return name
    return "pipeline"


__all__ = ["ComparedRun", "RunComparison", "SkippedRun", "compare_runs"]
