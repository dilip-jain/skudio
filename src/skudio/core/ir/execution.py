"""Execution ordering for graph consumers."""

from skudio.core.errors import IRError
from skudio.core.ir.graph import Graph
from skudio.core.ir.nodes import Node


def execution_order(graph: Graph) -> list[Node]:
    """Return nodes in deterministic topological order.

    Explicit child graphs use their node-list order for composite semantics;
    edges define ordering for ordinary executable graphs.
    """
    nodes_by_id = {node.id: node for node in graph.nodes}
    positions = {node.id: index for index, node in enumerate(graph.nodes)}
    indegree = dict.fromkeys(nodes_by_id, 0)
    successors: dict[str, set[str]] = {node_id: set() for node_id in nodes_by_id}

    for edge in graph.edges:
        source = edge.src.node_id
        target = edge.dst.node_id
        if source not in nodes_by_id or target not in nodes_by_id:
            raise IRError(
                "Cannot order graph with an edge to an unknown node",
                path="edges",
                context={"source": source, "target": target},
            )
        if target not in successors[source]:
            successors[source].add(target)
            indegree[target] += 1

    ready = [node_id for node_id, degree in indegree.items() if degree == 0]
    ready.sort(key=positions.__getitem__)
    ordered: list[Node] = []

    while ready:
        node_id = ready.pop(0)
        ordered.append(nodes_by_id[node_id])
        for successor in sorted(successors[node_id], key=positions.__getitem__):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
        ready.sort(key=positions.__getitem__)

    if len(ordered) != len(graph.nodes):
        raise IRError("Graph contains a cycle and cannot be ordered", path="edges")
    return ordered


__all__ = ["execution_order"]
