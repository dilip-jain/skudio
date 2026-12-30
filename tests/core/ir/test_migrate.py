"""Test: IR format versioning and migration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skudio.core.errors import IRError
from skudio.core.ir import ComponentRef, Graph, LiteralValue, Node, load_graph
from skudio.core.ir.canonical import canonical_json
from skudio.core.ir.migrate import upgrade_document
from skudio.execution.result import TrainingResult
from skudio.experiments.persist import load_run, save_run
from skudio.experiments.project import Project


def _graph() -> Graph:
    node = Node(
        id="lr",
        kind="estimator",
        component=ComponentRef(
            provider="sklearn", qualname="sklearn.linear_model.LogisticRegression"
        ),
        params={"C": LiteralValue(value=2.0)},
    )
    return Graph(id="g", name="lr", nodes=[node])


def test_current_version_document_round_trips() -> None:
    """Test: a current-format document loads unchanged."""
    graph = _graph()
    assert load_graph(canonical_json(graph)) == graph


def test_missing_version_is_read_as_current() -> None:
    """Test: documents written before versioning default to the current format."""
    document = _graph().model_dump(mode="json")
    del document["ir_version"]
    assert upgrade_document(document)["id"] == "g"


def test_upgrade_chain_runs_in_order_and_stamps_versions() -> None:
    """Test: a multi-step migration applies each step and ends at the current version."""
    steps = {
        "0.0": ("0.0.5", lambda doc: {**doc, "name": doc["name"] + "+a"}),
        "0.0.5": ("0.1", lambda doc: {**doc, "name": doc["name"] + "+b"}),
    }
    upgraded = upgrade_document({"ir_version": "0.0", "name": "x"}, upgrades=steps)
    assert upgraded == {"ir_version": "0.1", "name": "x+a+b"}


def test_upgrade_does_not_mutate_the_input() -> None:
    """Test: migrating works on a copy so the stored document is untouched."""
    original = {"ir_version": "0.0", "name": "x", "nodes": []}
    steps = {"0.0": ("0.1", lambda doc: {**doc, "nodes": doc["nodes"] + ["n"]})}
    upgrade_document(original, upgrades=steps)
    assert original == {"ir_version": "0.0", "name": "x", "nodes": []}


def test_newer_format_asks_the_user_to_upgrade_skudio() -> None:
    """Test: a document from a newer skudio is rejected with an actionable message."""
    with pytest.raises(IRError, match="newer skudio"):
        upgrade_document({"ir_version": "9.0"})


def test_unknown_older_format_reports_no_migration_path() -> None:
    """Test: an older format without a migration is rejected, not guessed at."""
    with pytest.raises(IRError, match="No migration path"):
        upgrade_document({"ir_version": "0.0"})


def test_migration_cycles_are_detected() -> None:
    """Test: a misconfigured loop fails instead of hanging."""
    steps = {
        "0.0": ("0.0.5", lambda doc: doc),
        "0.0.5": ("0.0", lambda doc: doc),
    }
    with pytest.raises(IRError, match="cycle"):
        upgrade_document({"ir_version": "0.0"}, upgrades=steps)


def test_non_string_version_is_rejected() -> None:
    """Test: a malformed version field is a clear error."""
    with pytest.raises(IRError, match="non-string"):
        upgrade_document({"ir_version": 1})


def test_invalid_json_and_non_objects_are_rejected() -> None:
    """Test: structurally broken documents raise IRError."""
    with pytest.raises(IRError, match="not valid JSON"):
        load_graph("{nope")
    with pytest.raises(IRError, match="JSON object"):
        load_graph("[1, 2]")


def test_schema_violations_are_reported_with_context() -> None:
    """Test: a current-version document with a bad field names what is wrong."""
    document = _graph().model_dump(mode="json")
    document["nodes"][0]["kind"] = "not-a-kind"
    with pytest.raises(IRError, match="schema") as caught:
        load_graph(json.dumps(document))
    assert caught.value.context["errors"]


def test_load_run_uses_the_version_gate(tmp_path: Path) -> None:
    """Test: a stored run written by a newer skudio fails with a clear error."""
    project = Project.create(tmp_path / "proj", name="demo")
    run_id = save_run(project, graph=_graph(), result=TrainingResult(status="success"))
    ir_path = project.run_dir(run_id) / "ir.json"
    ir_path.write_text(ir_path.read_text(encoding="utf-8").replace('"0.1"', '"9.0"', 1))
    with pytest.raises(IRError, match="newer skudio"):
        load_run(project, run_id)
