"""Masked Temporal GCN Encoder for coalition-based encoding.

This module implements the masked encoder r_ψ(z|x_S) which maps masked
skeleton sequences (coalitions) to a Gaussian mixture distribution in
latent space.
"""

from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..graph.ntu_rgb_d import Graph
from .encoder import TCNBlock, SpatialGCNBlock, STGCNBlock


class MaskEmbedding(nn.Module):
    """Replaces masked positions with learned embeddings.
    
    Instead of leaving -1 values (which would corrupt GCN computations),
    we replace them with a learnable "unknown" embedding that the network
    learns to interpret as "missing data".
    
    Args:
        embed_dim: Dimension of the mask embedding (should match input channels).
    
    Example:
        >>> mask_embed = MaskEmbedding(embed_dim=3)
        >>> x = torch.randn(4, 3, 64, 25, 2)
        >>> mask = torch.ones(4, 64, 25, 2, dtype=torch.bool)
        >>> mask[:, :, 5:9, :] = False  # Mask left arm
        >>> x_masked = mask_embed(x, mask)
    """
    
    def __init__(self, embed_dim: int):
        super().__init__()
        self.mask_embed = nn.Parameter(torch.zeros(embed_dim))
        nn.init.normal_(self.mask_embed, mean=0, std=0.02)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Replace masked positions with learned embedding.
        
        Args:
            x: Input tensor of shape (B, C, T, V, M).
            mask: Boolean mask of shape (B, T, V, M). True = keep, False = mask.
        
        Returns:
            Tensor with masked positions replaced by learned embedding.
        """
        # Expand mask to match x dimensions
        # mask: (B, T, V, M) -> (B, 1, T, V, M) -> (B, C, T, V, M)
        mask_expanded = mask.unsqueeze(1).expand_as(x)
        
        # Create embedding tensor
        # mask_embed: (C,) -> (1, C, 1, 1, 1) -> broadcast to (B, C, T, V, M)
        embed = self.mask_embed.view(1, -1, 1, 1, 1).expand_as(x)
        
        # Replace masked positions
        x_masked = torch.where(mask_expanded, x, embed)
        
        return x_masked


class GaussianMixtureHead(nn.Module):
    """Output head for Gaussian mixture parameters.
    
    Produces mixture weights, means, and log variances for K Gaussian
    components in the latent space.
    
    Args:
        in_features: Number of input features.
        latent_dim: Dimension of the latent space.
        num_components: Number of mixture components. Default: 2.
    """
    
    def __init__(
        self,
        in_features: int,
        latent_dim: int,
        num_components: int = 2,
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.num_components = num_components
        
        # Mixture weights (unnormalized)
        self.fc_weights = nn.Linear(in_features, num_components)
        
        # Means for each component
        self.fc_mu = nn.Linear(in_features, num_components * latent_dim)
        
        # Log variances for each component
        self.fc_logvar = nn.Linear(in_features, num_components * latent_dim)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Gaussian mixture parameters.
        
        Args:
            x: Input features of shape (B, in_features).
        
        Returns:
            Tuple of (weights, mus, log_vars):
                - weights: Mixture weights of shape (B, K), summing to 1.
                - mus: Means of shape (B, K, latent_dim).
                - log_vars: Log variances of shape (B, K, latent_dim).
        """
        B = x.shape[0]
        
        # Mixture weights with softmax normalization
        weights = F.softmax(self.fc_weights(x), dim=-1)  # (B, K)
        
        # Means reshaped to (B, K, latent_dim)
        mus = self.fc_mu(x).view(B, self.num_components, self.latent_dim)
        
        # Log variances reshaped to (B, K, latent_dim)
        log_vars = self.fc_logvar(x).view(B, self.num_components, self.latent_dim)
        
        return weights, mus, log_vars


class MaskedTemporalGCNEncoder(nn.Module):
    """Masked Temporal Graph Convolutional Network Encoder.
    
    Encodes masked skeleton sequences (coalitions x_S) into a Gaussian
    mixture distribution in latent space. This is the r_ψ(z|x_S) component
    of the VAE that enables on-manifold SHAP computation.
    
    The encoder handles masked inputs by:
    1. Replacing -1 (or masked positions) with a learned embedding
    2. Processing through ST-GCN blocks
    3. Outputting a Gaussian mixture with K components
    
    Output distribution:
        r_ψ(z|x_S) = Σ_j w_j(x_S) * N(μ_j(x_S), σ_j²(x_S))
    
    Args:
        in_channels: Number of input channels (3 for xyz). Default: 3.
        latent_dim: Dimension of the latent space. Default: 16.
        hidden_dim: Hidden dimension for ST-GCN blocks. Default: 128.
        num_gcn_layers: Number of ST-GCN blocks. Default: 4.
        num_joints: Number of skeleton joints. Default: 25.
        num_persons: Maximum number of persons per frame. Default: 2.
        num_components: Number of Gaussian mixture components. Default: 2.
        dropout: Dropout probability. Default: 0.0.
    
    Example:
        >>> encoder = MaskedTemporalGCNEncoder(latent_dim=16, num_components=2)
        >>> x = torch.randn(4, 3, 64, 25, 2)  # Full skeleton
        >>> mask = torch.ones(4, 64, 25, 2, dtype=torch.bool)
        >>> mask[:, :, 5:9, :] = False  # Mask left arm
        >>> weights, mus, log_vars = encoder(x, mask)
        >>> weights.shape  # (4, 2) - mixture weights
        >>> mus.shape  # (4, 2, 16) - means for each component
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        latent_dim: int = 16,
        hidden_dim: int = 128,
        num_gcn_layers: int = 4,
        num_joints: int = 25,
        num_persons: int = 2,
        num_components: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_joints = num_joints
        self.num_persons = num_persons
        self.num_components = num_components
        
        # Mask embedding to replace masked values
        self.mask_embedding = MaskEmbedding(embed_dim=in_channels)
        
        # Build adjacency matrix from NTU skeleton graph
        graph = Graph(labeling_mode='spatial')
        adj = torch.tensor(graph.A.sum(axis=0), dtype=torch.float32)
        self.register_buffer("adj", adj)
        
        # Input batch normalization
        self.bn_in = nn.BatchNorm1d(in_channels * num_joints)
        
        # ST-GCN blocks with progressive channel expansion
        self.layers = nn.ModuleList()
        # Dynamically create channel progression based on num_gcn_layers
        # Strategy: Start at in_channels, gradually expand to hidden_dim
        if num_gcn_layers == 1:
            channels = [in_channels, hidden_dim]
            strides = [2]
        elif num_gcn_layers == 2:
            channels = [in_channels, hidden_dim // 2, hidden_dim]
            strides = [1, 2]
        elif num_gcn_layers == 3:
            channels = [in_channels, hidden_dim // 2, hidden_dim, hidden_dim]
            strides = [1, 2, 2]
        else:  # num_gcn_layers >= 4
            # For 4+ layers: in_channels -> hidden_dim//2 -> hidden_dim -> ... -> hidden_dim
            channels = [in_channels, hidden_dim // 2] + [hidden_dim] * (num_gcn_layers - 1)
            # Distribute temporal downsampling: downsample at second and last layers
            strides = []
            for i in range(num_gcn_layers):
                if i == 1 or i == num_gcn_layers - 1:
                    strides.append(2)  # Temporal downsampling
                else:
                    strides.append(1)  # No downsampling
        
        for i in range(num_gcn_layers):
            self.layers.append(
                STGCNBlock(
                    channels[i],
                    channels[i + 1],
                    adj,
                    stride=strides[i],
                    dropout=dropout,
                )
            )
        
        # Global pooling
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # Gaussian mixture output head
        self.gmm_head = GaussianMixtureHead(
            in_features=hidden_dim,
            latent_dim=latent_dim,
            num_components=num_components,
        )
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode masked skeleton sequence to Gaussian mixture parameters.
        
        Args:
            x: Input skeleton sequence of shape (B, C, T, V, M).
               Masked positions can be marked with -1 values.
            mask: Optional boolean mask of shape (B, T, V, M).
                  True = keep, False = mask.
                  If None, mask is inferred from -1 values in x.
        
        Returns:
            Tuple of (weights, mus, log_vars):
                - weights: Mixture weights of shape (B, K).
                - mus: Means of shape (B, K, latent_dim).
                - log_vars: Log variances of shape (B, K, latent_dim).
        """
        B, C, T, V, M = x.shape
        
        # Infer mask from -1 values if not provided
        if mask is None:
            # Check if any channel has -1 value
            mask = ~(x[:, 0, :, :, :] == -1)  # (B, T, V, M)
        
        # Apply mask embedding
        x = self.mask_embedding(x, mask)
        
        # Reshape: (B, C, T, V, M) -> (B*M, C, T, V)
        x = x.permute(0, 4, 1, 2, 3).contiguous()  # (B, M, C, T, V)
        x = x.view(B * M, C, T, V)
        
        # Input normalization
        x_bn = x.permute(0, 2, 1, 3).contiguous()  # (B*M, T, C, V)
        x_bn = x_bn.view(B * M * T, C * V)
        x_bn = self.bn_in(x_bn)
        x_bn = x_bn.view(B * M, T, C, V)
        x = x_bn.permute(0, 2, 1, 3).contiguous()  # (B*M, C, T, V)
        
        # Apply ST-GCN blocks
        for layer in self.layers:
            x = layer(x)
        
        # Global pooling: (B*M, C, T', V) -> (B*M, C)
        x = self.pool(x).squeeze(-1).squeeze(-1)
        
        # Reshape back: (B*M, C) -> (B, M, C)
        x = x.view(B, M, -1)
        
        # Average over persons
        x = x.mean(dim=1)  # (B, C)
        
        # Get Gaussian mixture parameters
        weights, mus, log_vars = self.gmm_head(x)
        
        return weights, mus, log_vars
    
    def encode(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Alias for forward method.
        
        Args:
            x: Input skeleton sequence of shape (B, C, T, V, M).
            mask: Optional boolean mask of shape (B, T, V, M).
        
        Returns:
            Tuple of (weights, mus, log_vars).
        """
        return self.forward(x, mask)
    
    def sample(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """Sample from the Gaussian mixture distribution.
        
        Args:
            x: Input skeleton sequence of shape (B, C, T, V, M).
            mask: Optional boolean mask of shape (B, T, V, M).
            num_samples: Number of samples to draw. Default: 1.
        
        Returns:
            Samples from the mixture distribution of shape (B, latent_dim)
            if num_samples=1, else (B, num_samples, latent_dim).
        """
        weights, mus, log_vars = self.forward(x, mask)
        
        B, K, D = mus.shape
        
        # Sample component indices based on mixture weights
        # weights: (B, K)
        component_indices = torch.multinomial(weights, num_samples, replacement=True)  # (B, num_samples)
        
        # Gather means and log_vars for sampled components
        # mus: (B, K, D) -> gather -> (B, num_samples, D)
        mus_sampled = torch.gather(
            mus, 1,
            component_indices.unsqueeze(-1).expand(-1, -1, D)
        )
        log_vars_sampled = torch.gather(
            log_vars, 1,
            component_indices.unsqueeze(-1).expand(-1, -1, D)
        )
        
        # Reparameterization trick
        std = torch.exp(0.5 * log_vars_sampled)
        eps = torch.randn_like(std)
        samples = mus_sampled + eps * std  # (B, num_samples, D)
        
        if num_samples == 1:
            samples = samples.squeeze(1)  # (B, D)
        
        return samples
    
    def log_prob(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute log probability of z under the Gaussian mixture.
        
        log r_ψ(z|x_S) = log Σ_j w_j * N(z; μ_j, σ_j²)
        
        Args:
            z: Latent vectors of shape (B, latent_dim).
            x: Input skeleton sequence of shape (B, C, T, V, M).
            mask: Optional boolean mask of shape (B, T, V, M).
        
        Returns:
            Log probabilities of shape (B,).
        """
        weights, mus, log_vars = self.forward(x, mask)
        
        # z: (B, D) -> (B, 1, D)
        z = z.unsqueeze(1)
        
        # Compute log probability for each component
        # log N(z; μ_j, σ_j²) = -0.5 * [log(2π) + log_var + (z - μ)² / var]
        log_2pi = torch.log(torch.tensor(2.0 * torch.pi, device=z.device))
        var = torch.exp(log_vars)
        
        # (B, K, D)
        log_probs = -0.5 * (log_2pi + log_vars + (z - mus).pow(2) / var)
        log_probs = log_probs.sum(dim=-1)  # (B, K)
        
        # Log-sum-exp for mixture
        log_weights = torch.log(weights + 1e-10)  # (B, K)
        log_prob = torch.logsumexp(log_weights + log_probs, dim=-1)  # (B,)
        
        return log_prob
