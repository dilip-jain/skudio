"""Local project directory: on-disk layout for datasets, IR, runs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from skudio.core.ir.refs import DatasetRef, DatasetSchema


class ProjectMeta(BaseModel):
    """On-disk metadata written to `project.json`."""

    model_config = ConfigDict(extra="forbid")

    name: str
    project_version: Literal[1] = 1


class Project:
    """A local project directory."""

    def __init__(self, root: str | Path) -> None:
        """Bind to `root`; does not touch the filesystem until `create` or `open`."""
        self.root = Path(root).resolve()

    @classmethod
    def create(cls, root: str | Path, *, name: str) -> Project:
        """Create the project directory layout under `root` and return the handle."""
        p = cls(root)
        p.root.mkdir(parents=True, exist_ok=True)
        p.datasets_dir.mkdir(exist_ok=True)
        p.experiments_dir.mkdir(exist_ok=True)
        write_text_atomic(p._meta_path, ProjectMeta(name=name).model_dump_json(indent=2))
        return p

    @classmethod
    def open(cls, root: str | Path) -> Project:
        """Open an existing project directory; raises if `project.json` is missing."""
        p = cls(root)
        if not p._meta_path.exists():
            raise FileNotFoundError(f"not a project directory: {p.root}")
        return p

    @property
    def datasets_dir(self) -> Path:
        """Return the `datasets/` subdirectory under the project root."""
        return self.root / "datasets"

    @property
    def experiments_dir(self) -> Path:
        """Return the `experiments/` subdirectory under the project root."""
        return self.root / "experiments"

    @property
    def _meta_path(self) -> Path:
        return self.root / "project.json"

    def meta(self) -> ProjectMeta:
        """Read and return `project.json` as a `ProjectMeta`."""
        return ProjectMeta.model_validate_json(self._meta_path.read_text(encoding="utf-8"))

    def run_dir(self, run_id: str) -> Path:
        """Return the on-disk directory for a run (creates it lazily elsewhere)."""
        return self._safe(self.experiments_dir / run_id)

    def dataset_dir(self, dataset_id: str) -> Path:
        """Return the on-disk directory for a dataset id."""
        return self._safe(self.datasets_dir / dataset_id)

    def import_dataset(
        self,
        content: bytes,
        *,
        filename: str = "data.csv",
        schema: DatasetSchema | None = None,
    ) -> DatasetRef:
        """Persist CSV bytes by content hash and return their project reference."""
        if not content:
            raise ValueError("dataset content must not be empty")
        if Path(filename).suffix.lower() != ".csv":
            raise ValueError("only CSV datasets are supported")

        dataset_id = hashlib.sha256(content).hexdigest()
        directory = self.dataset_dir(dataset_id)
        directory.mkdir(parents=True, exist_ok=True)
        data_path = directory / "data.csv"
        manifest_path = directory / "dataset.json"

        if not data_path.exists():
            data_path.write_bytes(content)
        if schema is None:
            # pylint: disable=import-outside-toplevel
            from skudio.data.reader import load_csv_with_schema
            _, schema = load_csv_with_schema(data_path)

        ref = DatasetRef(
            id=dataset_id,
            kind="csv",
            path=str(data_path.relative_to(self.root)),
            schema_=schema,
        )
        if not manifest_path.exists():
            write_json(manifest_path, ref.model_dump(mode="json"))
        return ref

    def resolve_dataset(self, ref: DatasetRef) -> Path:
        """Resolve a project-owned dataset reference after validating its path."""
        expected = self.dataset_dir(ref.id) / "data.csv"
        resolved = self._safe(self.root / ref.path)
        if resolved != expected:
            raise ValueError("dataset reference does not point to its content-addressed asset")
        if not resolved.is_file():
            raise FileNotFoundError(f"dataset asset is missing: {ref.id}")
        return resolved

    def list_daatsets(self) -> list[DatasetRef]:
        """Return persisted dataset references in deterministic ID order."""
        if not self.datasets_dir.exists():
            return []

        datasets: list[DatasetRef] = []
        for directory in sorted(self.datasets_dir.iterdir(), key=lambda path: path.name):
            manifest = directory / "dataset.json"
            if directory.is_dir() and manifest.is_file():
                datasets.append(DatasetRef.model_validate(load_json(manifest)))
        return datasets

    def _safe(self, path: Path) -> Path:
        """Reject paths outside the project root."""
        resolved = path.resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"path escapes project root: {path}") from exc
        return resolved

def load_json(path: Path) -> object:
    """Read and decode a JSON file at `path`."""
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path: Path, obj: object) -> None:
    """Serialise `obj` to JSON at `path`, creating parent dirs as needed."""
    write_text_atomic(path, json.dumps(obj, indent=2, ensure_ascii=False))


def write_text_atomic(path: Path, content: str) -> None:
    """Replace a text file atomically after writing it beside the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
