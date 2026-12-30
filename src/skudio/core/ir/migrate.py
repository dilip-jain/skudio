"""Load persisted IR documents, upgrading older format versions in memory."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import ValidationError

from skudio.core.errors import IRError
from skudio.core.ir.graph import IR_VERSION, Graph

Upgrade = Callable[[dict[str, Any]], dict[str, Any]]

# Maps a format version to (next version, function upgrading a document to it).
UPGRADES: dict[str, tuple[str, Upgrade]] = {}


def load_graph(text: str) -> Graph:
    """Parse an IR JSON document into a `Graph`; the source text is never rewritten."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise IRError(f"IR document is not valid JSON: {exc.msg}") from exc

    try:
        return Graph.model_validate(upgrade_document(data))
    except ValidationError as exc:
        raise IRError(
            "IR document does not match the schema",
            context={"errors": exc.errors(include_url=False, include_context=False)},
        ) from exc


def upgrade_document(
    data: object,
    *,
    current: str = IR_VERSION,
    upgrades: Mapping[str, tuple[str, Upgrade]] | None = None,
) -> dict[str, Any]:
    """Return `data` upgraded to the `current` format version, without mutating the input."""
    if not isinstance(data, dict):
        raise IRError("IR document must be a JSON object")

    table = UPGRADES if upgrades is None else upgrades
    document = copy.deepcopy(data)
    version = document.get("ir_version", current)
    visited: set[str] = set()

    while version != current:
        if not isinstance(version, str):
            raise IRError("IR document has a non-string ir_version", context={"value": version})
        if version in visited:
            raise IRError("IR migrations form a cycle", context={"version": version})
        visited.add(version)

        step = table.get(version)
        if step is None:
            raise IRError(_unsupported_message(version, current), context={"version": version})
        version, upgrade = step
        document = upgrade(document)
        document["ir_version"] = version
    return document


def _unsupported_message(version: str, current: str) -> str:
    found, supported = _version_key(version), _version_key(current)
    if found is not None and supported is not None and found > supported:
        return (
            f"IR format {version} was written by a newer skudio; "
            f"this version reads {current}. Upgrade skudio to open it."
        )
    return f"No migration path from IR format {version} to {current}"


def _version_key(version: str) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return None


__all__ = ["UPGRADES", "Upgrade", "load_graph", "upgrade_document"]
