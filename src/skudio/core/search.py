"""Lower validated IR search spaces into finite sklearn grids."""

from __future__ import annotations

from typing import Any

from skudio.core.ir.graph import Graph
from skudio.core.ir.params import ChoiceSpace, LiteralValue, RangeSpace, SearchSpace


class SearchLoweringError(ValueError):
    """A search space cannot be lowered for the selected search strategy."""


def finite_search_grid(graph: Graph) -> dict[str, list[Any]]:
    """Return finite parameter grids from search spaces in a child graph."""
    executable = [node for node in graph.nodes if node.kind not in {"dataset", "search"}]
    grid: dict[str, list[Any]] = {}
    for node in executable:
        for name, value in node.params.items():
            if not isinstance(value, SearchSpace):
                continue
            key = name if len(executable) == 1 else f"{node.id}__{name}"
            grid[key] = _finite_values(value)
    return grid


def strip_search_spaces(graph: Graph) -> Graph:
    """Return a copy of a search child graph without search-only parameters."""
    nodes = []
    for node in graph.nodes:
        params = {
            name: value
            for name, value in node.params.items()
            if isinstance(value, LiteralValue) or not isinstance(value, SearchSpace)
        }
        nodes.append(node.model_copy(update={"params": params}))
    return graph.model_copy(update={"nodes": nodes})


def _finite_values(value: SearchSpace) -> list[Any]:
    space = value.space
    if isinstance(space, ChoiceSpace):
        if not space.choices:
            raise SearchLoweringError("choice search space must not be empty")
        return list(space.choices)
    if isinstance(space, RangeSpace):
        if space.log:
            raise SearchLoweringError("log ranges require randomized search")
        if space.step is None:
            return [space.low, space.high]
        count = int((space.high - space.low) // space.step)
        values = [space.low + index * space.step for index in range(count + 1)]
        if values[-1] != space.high:
            values.append(space.high)
        return values
    raise SearchLoweringError("continuous distributions require randomized search")


__all__ = ["SearchLoweringError", "finite_search_grid", "strip_search_spaces"]
