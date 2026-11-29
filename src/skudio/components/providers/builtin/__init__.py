"""Register skudio's built-in transformers."""

from skudio import __version__
from skudio.components.metadata import ComponentMetadata, ParamDescriptor, WidgetHint
from skudio.components.registry import Registry

def _p(
    name: str,
    default: object,
    *,
    widget: WidgetHint = "toggle",
) -> ParamDescriptor:
    return ParamDescriptor(name=name, default=default, widget=widget, tier="basic")

_MANIFEST: list[ComponentMetadata] = [
    ComponentMetadata(
        qualname="skudio.builtin.transformers.DatePartsExtractor",
        display_name="Date Parts Extractor",
        category="preprocessing",
        description="Emit year/month/day/dayofweek/hour numeric features from datetime columns.",
        params=[
            _p("year", True),
            _p("month", True),
            _p("day", True),
            _p("dayofweek", True),
            _p("hour", False),
        ],
    ),
]

def register_builtin_components(registry: Registry) -> None:
    """Register skudio's built-in transformers into `registry`."""
    for meta in _MANIFEST:
        stamped = meta if meta.version else meta.model_copy(update={"version": __version__})
        registry.register(stamped)
