"""Typed configuration for supervised evaluation runs."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from skudio.components import Task


class EvaluationConfig(BaseModel):
    """Reproducible train/test and cross-validation settings."""

    model_config = ConfigDict(extra="forbid")

    task: Task = "classification"
    test_size: float = Field(default=0.25, gt=0.0, lt=1.0)
    random_state: int = 0
    cv: int | None = Field(default=None, gt=2, le=20)
    scoring: str | None = None
    stratify: bool = True
    max_search_fits: int = Field(default=1000, ge=1)

    @model_validator(mode="after")
    def _validate_scoring(self) -> EvaluationConfig:
        """Apply task-aware default scoring and reject classification r2."""
        if self.scoring == "r2" and self.task == "classification":
            raise ValueError("r2 scoring is not valid for classification")
        if self.scoring is None and self.task == "regression" and self.cv is not None:
            self.scoring = "r2"
        return self


__all__ = ["EvaluationConfig"]
