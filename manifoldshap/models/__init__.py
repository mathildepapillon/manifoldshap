"""Models for ManifoldSHAP - Lie VAE for SHAP analysis."""

from .lie_vae import (
    GaussianGRU,
    DecoderGRU,
    DecoderGRULie,
    MaskedGaussianGRU,
    LieVAE,
)
try:
    from .lie_vae_lightning import LieVAELightningModule
except ImportError:
    LieVAELightningModule = None  # type: ignore[assignment,misc]

__all__ = [
    "GaussianGRU",
    "DecoderGRU",
    "DecoderGRULie",
    "MaskedGaussianGRU",
    "LieVAE",
    "LieVAELightningModule",
]
