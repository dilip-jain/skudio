"""Training Result."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from skudio.execution.config import EvaluationConfig

Status = Literal["success", "failed"]


class Metrics(BaseModel):
    """Task-appropriate scalar metrics from a training run."""
    model_config = ConfigDict(extra="allow")

    # classification
    accuracy: float | None = None
    f1: float | None = None
    precision: float | None = None
    recall: float | None = None
    roc_auc: float | None = None

    # regression
    r2: float | None = None
    mae: float | None = None
    rmse: float | None = None


class SearchCandidate(BaseModel):
    """One hyperparameter combination scored by cross-validation."""
    model_config = ConfigDict(extra="forbid")

    rank: int
    params: dict[str, Any]
    # None when every fold failed for this candidate.
    mean_score: float | None = None
    std_score: float | None = None


class SearchSummary(BaseModel):
    """Outcome of a GridSearchCV or RandomizedSearchCV run, with a bounded candidate list."""
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["grid", "randomized"]
    best_params: dict[str, Any]
    best_score: float | None = None
    n_candidates: int
    candidates: list[SearchCandidate] = []


class TrainingResult(BaseModel):
    """Everything a run produces, minus large arrays (which live on disk)."""
    model_config = ConfigDict(extra="forbid")

    status: Status
    metrics: Metrics = Metrics()
    confusion_matrix: list[list[int]] | None = None
    feature_importance: dict[str, float] | None = None
    cv_scores: list[float] | None = None
    error: str | None = None
    ir_hash: str = ""
    dataset_hash: str = ""
    duration_seconds: float = 0.0
    logs: list[str] = []
    predictions_path: str | None = None
    probabilities_path: str | None = None
    run_id: str | None = None
    extras: dict[str, Any] = {}
    evaluation: EvaluationConfig | None = None
    search: SearchSummary | None = None
