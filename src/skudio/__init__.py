"""skudio: a visual development environment for scikit-learn.""" 

from __future__ import annotations

from skudio.components.registry import Registry, default_registry
from skudio.core.codegen import emit_module, emit_script
from skudio.core.compiler import compile_graph
from skudio.core.ir import (
    ComponentRef,
    DatasetRef,
    Edge,
    Graph,
    LiteralValue,
    Node,
    NodeRef,
    PortSpec,
)
from skudio.core.validator import ValidationReport, validate
from skudio.experiments.persist import RunManifest, list_manifests, load_manifest
from skudio.experiments.project import Project

__version__ = "0.3.0"

NAME = "skudio"
TAGLINE = "A visual development environment for scikit-learn"

__all__ = [
    "NAME",
    "TAGLINE",
    "ComponentRef",
    "DatasetRef",
    "Edge",
    "Graph",
    "LiteralValue",
    "Node",
    "NodeRef",
    "PortSpec",
    "Project",
    "Registry",
    "RunManifest",
    "ValidationReport",
    "__version__",
    "compile_graph",
    "default_registry",
    "emit_module",
    "emit_script",
    "list_manifests",
    "load_manifest",
    "validate",
]
