"""Test: Persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from skudio.core.ir import ComponentRef, Edge, Graph, LiteralValue, Node, NodeRef, PortSpec
from skudio.execution.result import Metrics, TrainingResult
from skudio.experiments.persist import (
    list_manifests,
    list_runs,
    load_manifest,
    load_run,
    save_run
)
from skudio.experiments.project import Project, write_text_atomic


def _tiny_graph() -> Graph:
    return Graph(
        id="g",
        name="lr",
        nodes=[
            Node(id="data", kind="dataset", outputs=[PortSpec(name="out", type="dataframe")]),
            Node(
                id="lr",
                kind="estimator",
                component=ComponentRef(
                    provider="sklearn", qualname="sklearn.linear_model.LogisticRegression"
                ),
                params={"C": LiteralValue(value=1.0)},
            ),
        ],
        edges=[Edge(src=NodeRef(node_id="data", port="out"), dst=NodeRef(node_id="lr", port="in"))],
    )


def test_project_create_open_roundtrip(tmp_path: Path) -> None:
    """Test: project creation."""
    p = Project.create(tmp_path / "proj", name="demo")
    assert p.meta().name == "demo"
    reopened = Project.open(tmp_path / "proj")
    assert reopened.meta().name == "demo"


def test_write_text_atomic_replaces_existing_file(tmp_path: Path) -> None:
    """Test: atomic text writes preserve complete file contents."""
    path = tmp_path / "nested" / "state.json"
    write_text_atomic(path, "old")
    write_text_atomic(path, "new")

    assert path.read_text(encoding="utf-8") == "new"
    assert not list(path.parent.glob(".*state.json.*"))


def test_project_rejects_paths_outside_root(tmp_path: Path) -> None:
    """Test: project rejects path outside root."""
    p = Project.create(tmp_path / "proj", name="demo")
    # '..' twice: from proj/experiments/, that lands outside proj/.
    with pytest.raises(ValueError):
        p.run_dir("../../escape")


def test_import_dataset_is_content_addressed_and_idempotent(tmp_path: Path) -> None:
    """Test: dataset imports deduplicate by content."""
    p = Project.create(tmp_path / "proj", name="demo")
    content = b"age,label\n20,yes\n30,no\n"

    first = p.import_dataset(content, filename="uploaded.csv")
    second = p.import_dataset(content, filename="renamed.csv")

    assert first == second
    assert p.resolve_dataset(first).read_bytes() == content
    assert (p.dataset_dir(first.id) / "dataset.json").exists()


def test_resolve_dataset_rejects_path_mismatch(tmp_path: Path) -> None:
    """Test: dataset references cannot escape their content-addressed asset."""
    p = Project.create(tmp_path / "proj", name="demo")
    ref = p.import_dataset(b"x\n1\n")
    tampered = ref.model_copy(update={"path": "../outside.csv"})

    with pytest.raises(ValueError):
        p.resolve_dataset(tampered)


def test_list_datasets_returns_sorted_references(tmp_path: Path) -> None:
    """Test: dataset catalog lists persisted assets deterministically."""
    p = Project.create(tmp_path / "proj", name="demo")
    first = p.import_dataset(b"first\n1\n")
    second = p.import_dataset(b"second\n2\n")

    listed = p.list_daatsets()

    assert [ref.id for ref in listed] == sorted((first.id, second.id))


def test_save_run_writes_expected_files(tmp_path: Path) -> None:
    """Test: Save run."""
    p = Project.create(tmp_path / "proj", name="demo")
    graph = _tiny_graph()
    result = TrainingResult(status="success", metrics=Metrics(accuracy=0.99))
    rid = save_run(p, graph=graph, result=result)
    d = p.run_dir(rid)
    assert (d / "ir.json").exists()
    assert (d / "result.json").exists()
    # Codegen may fail without sklearn; either way, one of these paths exists.
    assert (d / "generated.py").exists() or (d / "generated.py.error").exists()
    assert (d / "manifest.json").exists()


def test_run_manifest_records_dataset_identity(tmp_path: Path) -> None:
    """Test: run manifest identifies the dataset without loading the model."""
    p = Project.create(tmp_path / "proj", name="demo")
    dataset = p.import_dataset(b"x,y\n1,yes\n2,no\n")
    graph = _tiny_graph().model_copy(update={"dataset_ref": dataset})
    result = TrainingResult(
        status="success", metrics=Metrics(accuracy=0.99), dataset_hash=dataset.id
    )

    rid = save_run(p, graph=graph, result=result)
    manifest = load_manifest(p, rid)

    assert manifest.dataset_id == dataset.id
    assert manifest.dataset_hash == dataset.id
    assert manifest.dataset_path == dataset.path
    assert manifest.status == "success"


def test_load_run_returns_saved_pair(tmp_path: Path) -> None:
    """Test: load run."""
    p = Project.create(tmp_path / "proj", name="demo")
    graph = _tiny_graph()
    result = TrainingResult(status="success", metrics=Metrics(accuracy=0.42))
    rid = save_run(p, graph=graph, result=result)
    got_graph, got_result = load_run(p, rid)
    assert got_result.metrics.accuracy == 0.42
    assert got_graph.id == graph.id


def test_list_runs_reflects_directory(tmp_path: Path) -> None:
    """Test: list runs."""
    p = Project.create(tmp_path / "proj", name="demo")
    assert list_runs(p) == []
    save_run(
        p,
        graph=_tiny_graph(),
        result=TrainingResult(status="success", metrics=Metrics(accuracy=0.5)),
    )
    save_run(
        p,
        graph=_tiny_graph(),
        result=TrainingResult(status="success", metrics=Metrics(accuracy=0.7)),
    )
    assert len(list_runs(p)) == 2


def test_list_manifests_reads_run_summaries(tmp_path: Path) -> None:
    """Test: manifest catalog avoids loading full run artifacts."""
    p = Project.create(tmp_path / "proj", name="demo")
    save_run(p, graph=_tiny_graph(), result=TrainingResult(status="success"))
    save_run(p, graph=_tiny_graph(), result=TrainingResult(status="failed", error="boom"))

    manifests = list_manifests(p)

    assert len(manifests) == 2
    assert [manifest.status for manifest in manifests] == ["success", "failed"]
