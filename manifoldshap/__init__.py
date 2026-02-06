"""ManifoldSHAP - Manifold-based SHAP analysis for skeleton action recognition."""

__version__ = "0.1.0"

from . import graph
from . import visualization

__all__ = [
    "graph",
    "visualization",
]

# Lazy imports for modules that may not be fully implemented yet
def __getattr__(name):
    if name == "models":
        from . import models
        return models
    elif name == "losses":
        from . import losses
        return losses
    elif name == "perturbations":
        from . import perturbations
        return perturbations
    elif name == "shap":
        from . import shap
        return shap
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
