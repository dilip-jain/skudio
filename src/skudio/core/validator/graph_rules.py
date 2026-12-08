"""Graph-shape rules: unique ids, edges, topology, acyclicity."""

from __future__ import annotations

from skudio.core.ir.graph import Graph
from skudio.core.ir.nodes import Node
from skudio.core.validator.report import ValidationIssue


def check_graph_shape(graph: Graph) -> list[ValidationIssue]:
    """Check unique ids, edge endpoints, and acyclicity across nested composites."""
    issues: list[ValidationIssue] = []
    issues.extend(_check_unique_ids(graph, path=""))
    issues.extend(_check_edges_reference_existing(graph, path=""))
    issues.extend(_check_duplicate_edges(graph, path=""))
    issues.extend(_check_input_cardinality(graph, path=""))
    issues.extend(_check_connectivity(graph, path=""))
    issues.extend(_check_reachability_and_terminals(graph, path=""))
    issues.extend(_check_acyclic(graph, path=""))
    for node in graph.nodes:
        if node.children is not None:
            issues.extend(check_graph_shape(node.children))
    return issues


def _check_duplicate_edges(graph: Graph, path: str) -> list[ValidationIssue]:
    """Reject repeated edges, which otherwise inflate port cardinality."""
    seen: set[tuple[str, str, str, str]] = set()
    issues: list[ValidationIssue] = []
    for index, edge in enumerate(graph.edges):
        key = (edge.src.node_id, edge.src.port, edge.dst.node_id, edge.dst.port)
        if key in seen:
            issues.append(ValidationIssue(
                severity="error",
                code="graph.duplicate_edge",
                path=f"{path}.edges[{index}]",
                message="duplicate edge",
            ))
        seen.add(key)
    return issues


def _check_input_cardinality(graph: Graph, path: str) -> list[ValidationIssue]:
    """Reject multiple edges targeting the same input port."""
    incoming: dict[tuple[str, str], list[int]] = {}
    for index, edge in enumerate(graph.edges):
        incoming.setdefault((edge.dst.node_id, edge.dst.port), []).append(index)

    issues: list[ValidationIssue] = []
    for (node_id, port), indexes in incoming.items():
        if len(indexes) > 1:
            issues.append(ValidationIssue(
                severity="error",
                code="graph.multiple_incoming_edges",
                path=f"{path}.edges[{indexes[-1]}].dst",
                message=f"input port {node_id}.{port} has multiple incoming edges",
            ))
    return issues


def _check_connectivity(graph: Graph, path: str) -> list[ValidationIssue]:
    """Reject isolated nodes when edges declare an executable topology."""
    if not graph.edges:
        return []

    connected: set[str] = set()
    for edge in graph.edges:
        connected.add(edge.src.node_id)
        connected.add(edge.dst.node_id)

    return [
        ValidationIssue(
            severity="error",
            code="graph.disconnected_node",
            path=f"{path}.nodes[{index}].id",
            message=f"node {node.id!r} is disconnected from the executable graph",
        )
        for index, node in enumerate(graph.nodes)
        if node.id not in connected
    ]


def _check_reachability_and_terminals(graph: Graph, path: str) -> list[ValidationIssue]:
    """Require edge-driven execution to start at data and end at a valid node."""
    if not graph.edges:
        return []

    nodes_by_id = {node.id: node for node in graph.nodes}
    successors: dict[str, set[str]] = {node.id: set() for node in graph.nodes}
    incoming: dict[str, int] = dict.fromkeys(nodes_by_id, 0)
    for edge in graph.edges:
        if edge.src.node_id not in nodes_by_id or edge.dst.node_id not in nodes_by_id:
            continue
        successors[edge.src.node_id].add(edge.dst.node_id)
        incoming[edge.dst.node_id] += 1

    dataset_ids = {node.id for node in graph.nodes if node.kind == "dataset"}
    issues: list[ValidationIssue] = []
    if not dataset_ids:
        issues.append(ValidationIssue(
            severity="error",
            code="graph.no_dataset_source",
            path=f"{path}nodes",
            message="edge-driven graph must contain a dataset source",
        ))
        return issues

    reachable: set[str] = set(dataset_ids)
    pending = list(dataset_ids)
    while pending:
        node_id = pending.pop()
        for successor in successors[node_id]:
            if successor not in reachable:
                reachable.add(successor)
                pending.append(successor)

    issues.extend(
        ValidationIssue(
            severity="error",
            code="graph.unreachable_node",
            path=f"{path}nodes[{index}].id",
            message=f"node {node.id!r} is not reachable from a dataset source",
        )
        for index, node in enumerate(graph.nodes)
        if node.id not in reachable
    )

    terminal_kinds = {
        "transformer", "estimator", "column_transformer", "feature_union", "pipeline", "search"
    }
    terminals = [
        node for node in graph.nodes
        if node.id in reachable and not successors[node.id]
    ]
    for node in terminals:
        if node.kind not in terminal_kinds:
            issues.append(ValidationIssue(
                severity="error",
                code="graph.invalid_terminal",
                path=f"{path}nodes[{node.id}].kind",
                message=f"node kind {node.kind!r} cannot be the terminal node",
            ))

    return issues


def _check_unique_ids(graph: Graph, path: str) -> list[ValidationIssue]:
    seen: dict[str, int] = {}
    issues: list[ValidationIssue] = []
    for i, node in enumerate(graph.nodes):
        if node.id in seen:
            issues.append(ValidationIssue(
                severity="error",
                code="graph.duplicate_node_id",
                path=f"{path}nodes[{i}].id",
                message=f"duplicate node id: {node.id}",
            ))
        seen[node.id] = i
    return issues


def _check_edges_reference_existing(graph: Graph, path: str) -> list[ValidationIssue]:
    id_to_node: dict[str, Node] = {n.id: n for n in graph.nodes}

    issues: list[ValidationIssue] = []
    for i, edge in enumerate(graph.edges):
        for side, ref in (("src", edge.src), ("dst", edge.dst)):

            node = id_to_node.get(ref.node_id)
            if node is None:
                issues.append(ValidationIssue(
                    severity="error",
                    code="graph.unknown_node_in_edge",
                    path=f"{path}edges[{i}].{side}",
                    message=f"edge references missing node {ref.node_id!r}",
                ))
                continue

            ports = node.outputs if side == "src" else node.inputs
            if ref.port and not any(p.name == ref.port for p in ports):
                issues.append(ValidationIssue(
                    severity="error",
                    code="graph.unknown_port_in_edge",
                    path=f"{path}edges[{i}].{side}",
                    message=f"node {ref.node_id!r} has no {side} port {ref.port!r}",
                ))

    return issues


def _check_acyclic(graph: Graph, path: str) -> list[ValidationIssue]:
    adj: dict[str, set[str]] = graph.get_adjacency_list()

    color: dict[str, int] = dict.fromkeys(adj, 0)  # 0=white 1=grey 2=black
    issues: list[ValidationIssue] = []

    def visit(u: str) -> bool:
        color[u] = 1
        for v in adj[u]:
            if color[v] == 1:
                return True
            if color[v] == 0 and visit(v):
                return True
        color[u] = 2
        return False

    for n in adj:
        if color[n] == 0 and visit(n):
            issues.append(ValidationIssue(
                severity="error",
                code="graph.cycle",
                path=f"{path}edges",
                message="graph contains a cycle",
            ))
            break

    return issues
