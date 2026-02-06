"""Manifold VAE for on-manifold SHAP computation.

This module implements the full VAE model that combines:
- Encoder q_φ(z|x): Maps full sequences to diagonal Gaussian
- Decoder p_θ(x|z): Reconstructs sequences from latent codes
- Masked Encoder r_ψ(z|x_S): Maps masked sequences to Gaussian mixture

Together, these enable on-manifold SHAP value computation by providing
estimates of p(x'|x_S) through the composition:
    p̂(x'|x_S) = ∫ p_θ(x'|z) r_ψ(z|x_S) dz
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .encoder import TemporalGCNEncoder
from .decoder import TemporalGCNDecoder
from .masked_encoder import MaskedTemporalGCNEncoder


def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """Reparameterization trick for sampling from diagonal Gaussian.
    
    z = μ + σ * ε, where ε ~ N(0, I)
    
    Args:
        mu: Mean of the distribution, shape (B, latent_dim).
        log_var: Log variance of the distribution, shape (B, latent_dim).
    
    Returns:
        Sampled latent vectors of shape (B, latent_dim).
    """
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mu + eps * std


class ManifoldVAE(nn.Module):
    """Variational Autoencoder for on-manifold SHAP computation.
    
    This VAE is designed for skeleton sequence data and enables on-manifold
    Shapley value computation through its masked encoder. The model learns
    the conditional distribution p(x'|x_S) for coalition-based perturbations.
    
    Components:
        - encoder: q_φ(z|x) - Encodes full sequences to diagonal Gaussian
        - decoder: p_θ(x|z) - Decodes latent codes to sequences
        - masked_encoder: r_ψ(z|x_S) - Encodes coalitions to Gaussian mixture
    
    Args:
        in_channels: Number of input channels (3 for xyz). Default: 3.
        latent_dim: Dimension of the latent space. Default: 16.
        hidden_dim: Hidden dimension for all networks. Default: 128.
        num_gcn_layers: Number of ST-GCN blocks. Default: 4.
        temporal_frames: Number of temporal frames. Default: 64.
        num_joints: Number of skeleton joints. Default: 25.
        num_persons: Maximum number of persons. Default: 2.
        num_components: Gaussian mixture components for r_ψ. Default: 2.
        dropout: Dropout probability. Default: 0.0.
    
    Example:
        >>> vae = ManifoldVAE(latent_dim=16)
        >>> x = torch.randn(4, 3, 64, 25, 2)  # Full sequence
        >>> 
        >>> # Standard VAE forward pass
        >>> x_recon, mu, log_var = vae(x)
        >>> 
        >>> # On-manifold generation from coalition
        >>> mask = torch.ones(4, 64, 25, 2, dtype=torch.bool)
        >>> mask[:, :, 5:9, :] = False  # Mask left arm
        >>> x_on_manifold = vae.generate_on_manifold(x, mask)
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        latent_dim: int = 16,
        hidden_dim: int = 128,
        num_gcn_layers: int = 4,
        temporal_frames: int = 64,
        num_joints: int = 25,
        num_persons: int = 2,
        num_components: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.temporal_frames = temporal_frames
        self.num_joints = num_joints
        self.num_persons = num_persons
        self.num_components = num_components
        
        # Encoder q_φ(z|x): full sequence -> diagonal Gaussian
        self.encoder = TemporalGCNEncoder(
            in_channels=in_channels,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            num_gcn_layers=num_gcn_layers,
            num_joints=num_joints,
            num_persons=num_persons,
            dropout=dropout,
        )
        
        # Decoder p_θ(x|z): latent -> sequence
        self.decoder = TemporalGCNDecoder(
            latent_dim=latent_dim,
            out_channels=in_channels,
            hidden_dim=hidden_dim,
            num_gcn_layers=num_gcn_layers,
            temporal_frames=temporal_frames,
            num_joints=num_joints,
            num_persons=num_persons,
            dropout=dropout,
        )
        
        # Masked encoder r_ψ(z|x_S): coalition -> Gaussian mixture
        self.masked_encoder = MaskedTemporalGCNEncoder(
            in_channels=in_channels,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            num_gcn_layers=num_gcn_layers,
            num_joints=num_joints,
            num_persons=num_persons,
            num_components=num_components,
            dropout=dropout,
        )
    
    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through encoder and decoder.
        
        Encodes the input, samples from the latent distribution, and
        reconstructs the sequence.
        
        Args:
            x: Input skeleton sequence of shape (B, C, T, V, M).
        
        Returns:
            Tuple of (x_recon, mu, log_var):
                - x_recon: Reconstructed sequence of shape (B, C, T, V, M).
                - mu: Mean of latent distribution of shape (B, latent_dim).
                - log_var: Log variance of shape (B, latent_dim).
        """
        # Encode
        mu, log_var = self.encoder(x)
        
        # Sample using reparameterization trick
        z = reparameterize(mu, log_var)
        
        # Decode
        x_recon = self.decoder(z)
        
        return x_recon, mu, log_var
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input to latent distribution parameters.
        
        Args:
            x: Input skeleton sequence of shape (B, C, T, V, M).
        
        Returns:
            Tuple of (mu, log_var).
        """
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vectors to sequences.
        
        Args:
            z: Latent vectors of shape (B, latent_dim).
        
        Returns:
            Reconstructed sequences of shape (B, C, T, V, M).
        """
        return self.decoder(z)
    
    def sample(self, num_samples: int = 1, device: Optional[torch.device] = None) -> torch.Tensor:
        """Sample sequences from the prior p(z) = N(0, I).
        
        Args:
            num_samples: Number of sequences to generate.
            device: Device to generate samples on.
        
        Returns:
            Generated sequences of shape (num_samples, C, T, V, M).
        """
        if device is None:
            device = next(self.parameters()).device
        
        z = torch.randn(num_samples, self.latent_dim, device=device)
        return self.decoder(z)
    
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input sequences.
        
        Uses the mean of the latent distribution (no sampling).
        
        Args:
            x: Input skeleton sequence of shape (B, C, T, V, M).
        
        Returns:
            Reconstructed sequences of shape (B, C, T, V, M).
        """
        mu, _ = self.encoder(x)
        return self.decoder(mu)
    
    def encode_masked(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode masked sequence (coalition) to Gaussian mixture.
        
        Args:
            x: Input skeleton sequence of shape (B, C, T, V, M).
               Masked positions can be marked with -1.
            mask: Optional boolean mask of shape (B, T, V, M).
        
        Returns:
            Tuple of (weights, mus, log_vars) from the masked encoder.
        """
        return self.masked_encoder(x, mask)
    
    def generate_on_manifold(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """Generate on-manifold sequences from a coalition.
        
        This implements the on-manifold generation:
            x' ~ p̂(x'|x_S) = ∫ p_θ(x'|z) r_ψ(z|x_S) dz
        
        by sampling z from the masked encoder's Gaussian mixture and
        decoding.
        
        Args:
            x: Input skeleton sequence of shape (B, C, T, V, M).
               Can contain -1 for masked positions.
            mask: Optional boolean mask of shape (B, T, V, M).
            num_samples: Number of on-manifold samples per input.
        
        Returns:
            On-manifold sequences of shape (B, C, T, V, M) if num_samples=1,
            else (B, num_samples, C, T, V, M).
        """
        # Sample from masked encoder's Gaussian mixture
        z = self.masked_encoder.sample(x, mask, num_samples=num_samples)
        
        if num_samples == 1:
            # z: (B, latent_dim)
            return self.decoder(z)
        else:
            # z: (B, num_samples, latent_dim)
            B, S, D = z.shape
            z_flat = z.view(B * S, D)
            x_recon = self.decoder(z_flat)  # (B*S, C, T, V, M)
            _, C, T, V, M = x_recon.shape
            return x_recon.view(B, S, C, T, V, M)
    
    def get_latent_representation(self, x: torch.Tensor) -> torch.Tensor:
        """Get latent representation (mean) for input sequences.
        
        Args:
            x: Input skeleton sequence of shape (B, C, T, V, M).
        
        Returns:
            Latent means of shape (B, latent_dim).
        """
        mu, _ = self.encoder(x)
        return mu
    
    def forward_with_masked(
        self,
        x: torch.Tensor,
        x_S: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with both full and masked sequences.
        
        This is the main training forward pass that computes all
        quantities needed for the ELBO loss.
        
        Args:
            x: Full input sequence of shape (B, C, T, V, M).
            x_S: Masked sequence of shape (B, C, T, V, M).
            mask: Optional boolean mask of shape (B, T, V, M).
        
        Returns:
            Dictionary containing:
                - x_recon: Reconstructed sequence
                - mu_q: Mean from encoder q_φ
                - log_var_q: Log variance from q_φ
                - weights_r: Mixture weights from r_ψ
                - mus_r: Mixture means from r_ψ
                - log_vars_r: Mixture log variances from r_ψ
                - z: Sampled latent from q_φ
        """
        # Encode full sequence with q_φ
        mu_q, log_var_q = self.encoder(x)
        
        # Sample z from q_φ
        z = reparameterize(mu_q, log_var_q)
        
        # Decode
        x_recon = self.decoder(z)
        
        # Encode masked sequence with r_ψ
        weights_r, mus_r, log_vars_r = self.masked_encoder(x_S, mask)
        
        return {
            "x_recon": x_recon,
            "mu_q": mu_q,
            "log_var_q": log_var_q,
            "weights_r": weights_r,
            "mus_r": mus_r,
            "log_vars_r": log_vars_r,
            "z": z,
        }
