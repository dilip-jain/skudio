"""Test: Compiler."""

from __future__ import annotations

import pytest

from skudio.core.compiler import compile_graph
from skudio.core.errors import CompilerError
from skudio.core.ir import (
    ChoiceSpace,
    ComponentRef,
    DistributionSpace,
    Edge,
    Graph,
    LiteralValue,
    Node,
    NodeRef,
    PortSpec,
    SearchSpace,
)

pytest.importorskip("sklearn")


def _lr_node(node_id: str = "lr", *, params: dict[str, object] | None = None) -> Node:
    return Node(
        id=node_id,
        kind="estimator",
        component=ComponentRef(
            provider="sklearn",
            qualname="sklearn.linear_model.LogisticRegression",
        ),
        params={
            k: v if isinstance(v, SearchSpace) else LiteralValue(value=v)
            for k, v in (params or {}).items()
        },
        inputs=[PortSpec(name="in", type="dataframe")],
    )


def _dataset_node() -> Node:
    return Node(id="data", kind="dataset", outputs=[PortSpec(name="out", type="dataframe")])


def _edge(src_id: str, dst_id: str) -> Edge:
    return Edge(
        src=NodeRef(node_id=src_id, port="out"),
        dst=NodeRef(node_id=dst_id, port="in"),
    )


def test_single_estimator_returns_bare_estimator() -> None:
    """Test: Estimator-only Graph."""
    from sklearn.linear_model import LogisticRegression  # pylint: disable=import-outside-toplevel

    graph = Graph(
        id="g", name="lr", nodes=[_dataset_node(), _lr_node()], edges=[_edge("data", "lr")]
    )
    est = compile_graph(graph)
    assert isinstance(est, LogisticRegression)


def test_linear_pipeline_step_names_match_ids() -> None:
    """Test: Linear Pipeline step names match ids."""
    from sklearn.pipeline import Pipeline  # pylint: disable=import-outside-toplevel

    scaler = Node(
        id="scaler",
        kind="transformer",
        component=ComponentRef(provider="sklearn", qualname="sklearn.preprocessing.StandardScaler"),
        inputs=[PortSpec(name="in", type="dataframe")],
        outputs=[PortSpec(name="out", type="dataframe")],
    )
    graph = Graph(
        id="g",
        name="linear",
        nodes=[_dataset_node(), scaler, _lr_node()],
        edges=[_edge("data", "scaler"), _edge("scaler", "lr")],
    )
    p = compile_graph(graph)
    assert isinstance(p, Pipeline)
    assert [name for name, _ in p.steps] == ["scaler", "lr"]


def test_edge_order_wins_over_serialized_node_order() -> None:
    """Test: Edge order wins over serialized node order."""
    from sklearn.pipeline import Pipeline  # pylint: disable=import-outside-toplevel

    scaler = Node(
        id="scaler",
        kind="transformer",
        component=ComponentRef(provider="sklearn", qualname="sklearn.preprocessing.StandardScaler"),
        inputs=[PortSpec(name="in", type="dataframe")],
        outputs=[PortSpec(name="out", type="dataframe")],
    )
    graph = Graph(
        id="g",
        name="reordered",
        nodes=[_dataset_node(), _lr_node(), scaler],
        edges=[_edge("data", "scaler"), _edge("scaler", "lr")],
    )

    g = compile_graph(graph)
    assert isinstance(g, Pipeline)
    assert [name for name, _ in g.steps] == ["scaler", "lr"]


def test_random_state_propagates_from_graph_root() -> None:
    """Test: Graph random_state must propagate."""
    graph = Graph(
        id="g",
        name="lr",
        random_state=42,
        nodes=[_dataset_node(), _lr_node()],
        edges=[_edge("data", "lr")],
    )
    est = compile_graph(graph)
    assert est.random_state == 42


def test_explicit_param_beats_graph_random_state() -> None:
    """Test: Set random_state explicit."""
    graph = Graph(
        id="g",
        name="lr",
        random_state=42,
        nodes=[_dataset_node(), _lr_node(params={"random_state": 7})],
        edges=[_edge("data", "lr")],
    )
    est = compile_graph(graph)
    assert est.random_state == 7


def test_component_without_random_state_slot_is_untouched() -> None:
    """Test: Components with no random_state parameter must not have one."""
    # GaussianNB doesn't have a random_state kwarg; injection must not attempt it.
    graph = Graph(
        id="g",
        name="nb",
        random_state=42,
        nodes=[
            _dataset_node(),
            Node(
                id="nb",
                kind="estimator",
                component=ComponentRef(
                    provider="sklearn",
                    qualname="sklearn.naive_bayes.GaussianNB",
                ),
                inputs=[PortSpec(name="in", type="dataframe")],
            ),
        ],
        edges=[_edge("data", "nb")],
    )
    est = compile_graph(graph)
    assert not hasattr(est, "random_state") or est.random_state is None


def test_empty_graph_raises() -> None:
    """Test: Empty graph."""
    graph = Graph(id="g", name="empty", nodes=[_dataset_node()], edges=[])
    with pytest.raises(CompilerError):
        compile_graph(graph)


def test_column_transformer_preserves_column_lists() -> None:
    """Test: ColumnTransformer must preserve column lists."""
    from sklearn.compose import ColumnTransformer  # pylint: disable=import-outside-toplevel

    scaler = Node(
        id="num",
        kind="transformer",
        component=ComponentRef(provider="sklearn", qualname="sklearn.preprocessing.StandardScaler"),
        params={"columns": LiteralValue(value=["a", "b"])},
    )

    ohe = Node(
        id="cat",
        kind="transformer",
        component=ComponentRef(provider="sklearn", qualname="sklearn.preprocessing.OneHotEncoder"),
        params={
            "columns": LiteralValue(value=["x"]),
            "handle_unknown": LiteralValue(value="ignore"),
        },
    )

    ct = Node(
        id="preproc",
        kind="column_transformer",
        children=Graph(id="ct_kids", nodes=[scaler, ohe], edges=[]),
        inputs=[PortSpec(name="in", type="dataframe")],
        outputs=[PortSpec(name="out", type="ndarray")],
    )

    graph = Graph(
        id="g",
        name="ct",
        nodes=[_dataset_node(), ct, _lr_node()],
        edges=[_edge("data", "preproc"), _edge("preproc", "lr")],
    )

    p = compile_graph(graph)
    ct_step = p.steps[0][1]
    assert isinstance(ct_step, ColumnTransformer)

    cols_by_name = {name: cols for name, _, cols in getattr(ct_step, "transformers")}
    assert cols_by_name["num"] == ["a", "b"]
    assert cols_by_name["cat"] == ["x"]


def test_grid_search_lowers_child_search_space() -> None:
    """Test: SearchSpace lowers to a GridSearchCV parameter grid."""
    # pylint: disable=import-outside-toplevel
    from sklearn.model_selection import GridSearchCV

    child = _lr_node(params={
        "C": SearchSpace(space=ChoiceSpace(choices=[0.1, 1.0])),
    })
    search = Node(
        id="search",
        kind="search",
        component=ComponentRef(
            provider="sklearn", qualname="sklearn.model_selection.GridSearchCV"
        ),
        children=Graph(id="search_child", nodes=[child]),
    )

    graph = Graph(id="g", name="search", nodes=[search])
    compiled = compile_graph(graph)

    assert isinstance(compiled, GridSearchCV)
    assert getattr(compiled, "param_grid") == {"C": [0.1, 1.0]}
    assert getattr(compiled, "estimator").get_params()["C"] == 1.0


def test_randomized_search_lowers_distributions() -> None:
    """Test: DistributionSpace lowers to RandomizedSearchCV scipy distributions."""
    # pylint: disable=import-outside-toplevel
    from sklearn.model_selection import RandomizedSearchCV

    child = _lr_node(params={
        "C": SearchSpace(space=DistributionSpace(dist="loguniform", low=0.001, high=10)),
        "max_iter": SearchSpace(space=DistributionSpace(dist="randint", low=100, high=200)),
    })
    search = Node(
        id="search",
        kind="search",
        component=ComponentRef(
            provider="sklearn", qualname="sklearn.model_selection.RandomizedSearchCV"
        ),
        params={"n_iter": LiteralValue(value=5)},
        children=Graph(id="search_child", nodes=[child]),
    )

    compiled = compile_graph(Graph(id="g", name="search", nodes=[search]))

    assert isinstance(compiled, RandomizedSearchCV)
    assert getattr(compiled, "n_iter") == 5
    distributions = getattr(compiled, "param_distributions")
    assert distributions["C"].dist.name == "loguniform"
    assert distributions["C"].rvs(size=50, random_state=0).min() >= 0.001
    assert distributions["max_iter"].support() == (100, 200)
    assert getattr(compiled, "estimator").get_params()["C"] == 1.0


def test_grid_search_rejects_distribution_space() -> None:
    """Test: GridSearchCV cannot be built from a continuous distribution."""
    child = _lr_node(params={
        "C": SearchSpace(space=DistributionSpace(dist="uniform", low=0, high=1)),
    })
    search = Node(
        id="search",
        kind="search",
        component=ComponentRef(
            provider="sklearn", qualname="sklearn.model_selection.GridSearchCV"
        ),
        children=Graph(id="search_child", nodes=[child]),
    )

    with pytest.raises(CompilerError):
        compile_graph(Graph(id="g", name="search", nodes=[search]))
