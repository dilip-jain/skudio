"""Tests for the supported top-level library API."""

from __future__ import annotations

import skudio

def test_public_api_exports_core_workflow() -> None:
    """Test: top-lvel imports expose the core workflow."""
    assert skudio.__version__ == "0.3.0"
    assert skudio.Graph
    assert skudio.compile_graph
    assert skudio.emit_module
    assert skudio.validate
    assert skudio.Project

def test_public_api_has_no_duplicate_exports() -> None:
    """Test: public exports are deterministic and unique."""
    assert len(skudio.__all__) == len(set(skudio.__all__))
