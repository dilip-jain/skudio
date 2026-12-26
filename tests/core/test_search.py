"""Test search-space lowering."""

from __future__ import annotations

import pytest

from skudio.core.ir import (
    ChoiceSpace,
    ComponentRef,
    DistributionSpace,
    Graph,
    Node,
    RangeSpace,
    SearchSpace,
)
from skudio.core.search import (
    DistributionSpec,
    SearchLoweringError,
    finite_search_grid,
    randomized_search_space,
)


def _child(space: object) -> Graph:
    node = Node(
        id="lr",
        kind="estimator",
        component=ComponentRef(
            provider="sklearn", qualname="sklearn.linear_model.LogisticRegression"
        ),
        params={"C": SearchSpace(space=space)},  # type: ignore[arg-type]
    )
    return Graph(id="child", nodes=[node])


def test_randomized_lowers_distributions_to_scipy_calls() -> None:
    """Test: distributions lower to scipy.stats name and arguments."""
    uniform = randomized_search_space(
        _child(DistributionSpace(dist="uniform", low=0.1, high=0.5))
    )["C"]
    loguniform = randomized_search_space(
        _child(DistributionSpace(dist="loguniform", low=0.001, high=10))
    )["C"]

    assert isinstance(uniform, DistributionSpec)
    assert uniform.name == "uniform"
    assert uniform.args == pytest.approx((0.1, 0.4))
    assert loguniform == DistributionSpec("loguniform", (0.001, 10))


def test_randint_upper_bound_is_inclusive() -> None:
    """Test: IR randint bounds are inclusive, scipy's are not."""
    spec = randomized_search_space(
        _child(DistributionSpace(dist="randint", low=1, high=3))
    )["C"]

    assert spec == DistributionSpec("randint", (1, 4))


def test_randomized_keeps_choices_and_stepped_ranges_finite() -> None:
    """Test: finite spaces stay finite under randomized search."""
    choices = randomized_search_space(_child(ChoiceSpace(choices=[1, 2])))["C"]
    stepped = randomized_search_space(
        _child(RangeSpace(low=0, high=2, step=1))
    )["C"]

    assert choices == [1, 2]
    assert stepped == [0, 1, 2]


def test_log_range_becomes_loguniform() -> None:
    """Test: a log-scaled continuous range samples log-uniformly."""
    spec = randomized_search_space(
        _child(RangeSpace(low=0.01, high=1.0, log=True))
    )["C"]

    assert spec == DistributionSpec("loguniform", (0.01, 1.0))


@pytest.mark.parametrize(
    "space",
    [
        DistributionSpace(dist="loguniform", low=0, high=1),
        DistributionSpace(dist="uniform", low=1, high=1),
        DistributionSpace(dist="randint", low=1.5, high=3),
        DistributionSpace(dist="randint", low=3, high=1),
        RangeSpace(low=0.1, high=1.0, step=0.1, log=True),
    ],
)
def test_invalid_spaces_are_rejected(space: object) -> None:
    """Test: ill-formed spaces fail with a lowering error."""
    with pytest.raises(SearchLoweringError):
        randomized_search_space(_child(space))


def test_grid_search_still_rejects_distributions() -> None:
    """Test: exhaustive search cannot enumerate a continuous distribution."""
    with pytest.raises(SearchLoweringError):
        finite_search_grid(_child(DistributionSpace(dist="uniform", low=0, high=1)))
