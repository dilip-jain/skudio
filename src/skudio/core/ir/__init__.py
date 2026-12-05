"""Public API for building, serializing, and hashing pipeline graphs."""

from __future__ import annotations

from skudio.core.ir.canonical import canonical_json
from skudio.core.ir.execution import execution_order
from skudio.core.ir.edges import Edge, NodeRef
from skudio.core.ir.graph import Graph
from skudio.core.ir.nodes import Node, NODE_KINDS, NodeKind, UIHints
from skudio.core.ir.ports import PortSpec, PORT_TYPES, PortType
from skudio.core.ir.refs import ColumnSchema, DatasetSchema, ComponentRef, DatasetRef
from skudio.core.ir.params import (
    LiteralValue,
    Reference,
    ChoiceSpace,
    RangeSpace,
    DistributionSpace,
    SearchSpace,
    ParamValue,
)

__all__ = [
    "LiteralValue",
    "Reference",
    "ChoiceSpace",
    "RangeSpace",
    "DistributionSpace",
    "SearchSpace",
    "ParamValue",
    "Edge",
    "NodeRef",
    "execution_order",
    "Graph",
    "Node",
    "NODE_KINDS",
    "NodeKind",
    "UIHints",
    "PortSpec",
    "PORT_TYPES",
    "PortType",
    "ColumnSchema",
    "DatasetSchema",
    "ComponentRef",
    "DatasetRef",
]
