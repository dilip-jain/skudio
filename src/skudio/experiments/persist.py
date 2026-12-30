"""Persist a training run: IR, generated code, TrainingResult, fitted model."""

from __future__ import annotations

import secrets
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict

from skudio.core.codegen import emit_module
from skudio.core.ir.canonical import canonical_json
from skudio.core.ir.graph import Graph
from skudio.core.ir.migrate import load_graph
from skudio.execution.result import TrainingResult
from skudio.experiments.project import Project, write_text_atomic


class RunManifest(BaseModel):
    """Small inspectable manifest describing the inputs and outcome of a run."""
    model_config = ConfigDict(extra="forbid")

    run_id: str
    graph_id: str
    ir_hash: str
    dataset_id: str | None = None
    dataset_hash: str = ""
    dataset_path: str | None = None
    status: str
    created_at: str


def new_run_id() -> str:
    """Return a fresh run id: 'YYYYMMDDThhmmssZ-<hex4>'."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}-{secrets.token_hex(4)}"


def save_run(
    project: Project,
    *,
    graph: Graph,
    result: TrainingResult,
    fitted_model: Any | None = None,
    run_id: str | None = None,
) -> str:
    """Write run artifacts and an inspectable manifest."""
    rid = run_id or new_run_id()

    d = project.run_dir(rid)
    d.mkdir(parents=True, exist_ok=True)
    write_text_atomic(d / "ir.json", canonical_json(graph))
    write_text_atomic(d / "result.json", result.model_dump_json(indent=2))

    dataset_ref = graph.dataset_ref
    manifest = RunManifest(
        run_id=rid,
        graph_id=graph.id,
        ir_hash=result.ir_hash,
        dataset_id=dataset_ref.id if dataset_ref else None,
        dataset_hash=result.dataset_hash,
        dataset_path=dataset_ref.path if dataset_ref else None,
        status=result.status,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    write_text_atomic(d / "manifest.json", manifest.model_dump_json(indent=2))

    try:
        write_text_atomic(d / "generated.py", emit_module(graph))
    except Exception as exc:  # pylint: disable=broad-except  # codegen error must never block persistence
        write_text_atomic(d / "generated.py.error", f"{type(exc).__name__}: {exc}")

    if fitted_model is not None:
        import joblib  # pylint: disable=import-outside-toplevel
        joblib.dump(fitted_model, d / "pipeline.joblib")
    return rid


def load_run(project: Project, run_id: str) -> tuple[Graph, TrainingResult]:
    """Return the '(graph, result)' pair persisted under 'run_id'."""
    d = project.run_dir(run_id)
    graph = load_graph((d / "ir.json").read_text(encoding="utf-8"))
    result = TrainingResult.model_validate_json((d / "result.json").read_text(encoding="utf-8"))
    return graph, result


def load_manifest(project: Project, run_id: str) -> RunManifest:
    """Load the small run manifest loading the graph or model."""
    d = project.run_dir(run_id)
    return RunManifest.model_validate_json((d / "manifest.json").read_text(encoding="utf-8"))


def list_runs(project: Project) -> list[str]:
    """Return sorted run ids for every run directory under the project."""
    if not project.experiments_dir.exists():
        return []
    return sorted(p.name for p in project.experiments_dir.iterdir() if p.is_dir())


def list_manifests(project: Project) -> list[RunManifest]:
    """Return valid run manifests in deterministic run-id order."""
    manifests: list[RunManifest] = []
    for run_id in list_runs(project):
        manifest_path = project.run_dir(run_id) / "manifest.json"
        if manifest_path.is_file():
            manifests.append(RunManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            ))
    return manifests
