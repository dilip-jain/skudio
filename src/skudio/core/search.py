"""Lower validated IR search spaces into sklearn grids or randomized distributions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from skudio.core.ir.graph import Graph
from skudio.core.ir.params import ChoiceSpace, LiteralValue, RangeSpace, SearchSpace

RANDOMIZED_SEARCH = "sklearn.model_selection.RandomizedSearchCV"


class SearchLoweringError(ValueError):
    """A search space cannot be lowered for the selected search strategy."""


@dataclass(frozen=True)
class DistributionSpec:
    """A `scipy.stats` call, `name(*args)`, shared by the compiler and code generator."""

    name: Literal["uniform", "loguniform", "randint"]
    args: tuple[float, float]


def is_randomized(qualname: str) -> bool:
    """Return True when the search component samples distributions instead of a grid."""
    return qualname == RANDOMIZED_SEARCH


def finite_search_grid(graph: Graph) -> dict[str, list[Any]]:
    """Return finite parameter grids from search spaces in a child graph."""
    return _lower_graph(graph, _finite_values)


def randomized_search_space(graph: Graph) -> dict[str, list[Any] | DistributionSpec]:
    """Return sampling distributions or finite choices from search spaces in a child graph."""
    return _lower_graph(graph, _random_value)


def _lower_graph(graph: Graph, lower: Callable[[SearchSpace], Any]) -> dict[str, Any]:
    executable = [node for node in graph.nodes if node.kind not in {"dataset", "search"}]
    lowered: dict[str, Any] = {}
    for node in executable:
        for name, value in node.params.items():
            if not isinstance(value, SearchSpace):
                continue
            key = name if len(executable) == 1 else f"{node.id}_{name}"
            lowered[key] = lower(value)
    return lowered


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


def _random_value(value: SearchSpace) -> list[Any] | DistributionSpec:
    space = value.space
    if isinstance(space, ChoiceSpace):
        return _finite_values(value)
    if isinstance(space, RangeSpace):
        if space.step is not None:
            if space.log:
                raise SearchLoweringError("log ranges cannot have a step")
            return _finite_values(value)
        if space.log:
            return _loguniform(space.low, space.high)
        return _uniform(space.low, space.high)
    if space.dist == "uniform":
        return _uniform(space.low, space.high)
    if space.dist == "loguniform":
        return _loguniform(space.low, space.high)
    return _randint(space.low, space.high)


def _uniform(low: float, high: float) -> DistributionSpec:
    if not low < high:
        raise SearchLoweringError("uniform distribution requires low < high")
    return DistributionSpec("uniform", (low, high - low))


def _loguniform(low: float, high: float) -> DistributionSpec:
    if not 0 < low < high:
        raise SearchLoweringError("loguniform distribution requires 0 < low < high")
    return DistributionSpec("loguniform", (low, high))


def _randint(low: float, high: float) -> DistributionSpec:
    if not (float(low).is_integer() and float(high).is_integer()):
        raise SearchLoweringError("randint distribution requires integer bounds")
    if not low <= high:
        raise SearchLoweringError("randint distribution requires low <= high")
    # scipy's randint excludes the upper bound; the IR bounds are inclusive.
    return DistributionSpec("randint", (int(low), int(high) + 1))


__all__ = [
    "RANDOMIZED_SEARCH",
    "DistributionSpec",
    "SearchLoweringError",
    "finite_search_grid",
    "is_randomized",
    "randomized_search_space",
    "strip_search_spaces",
]
