"""Lie VAE with GRU-based recurrent architecture.

This module implements a recurrent VAE based on the Action2Motion architecture
(Guo et al., 2020) with extensions for SHAP-based explainability.

Architecture Lineage:
    Base architecture from Action2Motion (Guo et al., 2020):
    - GaussianGRU: Recurrent encoder with Gaussian output
    - DecoderGRU: Base recurrent decoder
    - DecoderGRULie: Decoder with Lie algebra parameterization for rotations
    
    New extensions for SHAP analysis:
    - GaussianMixtureHead: Gaussian mixture distribution head
    - MaskEmbedding: Learned embeddings for masked features
    - MaskedGaussianGRU: Masked encoder for coalition-based analysis
    - LieVAE: Full VAE orchestrating all components

Reference:
    Guo, C., Zuo, X., Wang, S., Zou, S., Sun, Q., Deng, A., Gong, M., & Cheng, L. (2020).
    Action2motion: Conditioned generation of 3d human motions.
    In Proceedings of the 28th ACM International Conference on Multimedia (pp. 2021-2029).
    https://arxiv.org/pdf/2007.15240.pdf
"""

import random
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from manifoldshap.losses.elbo import kl_gaussian_mixture


class GaussianGRU(nn.Module):
    """Recurrent Gaussian encoder using GRU cells.
    
    ARCHITECTURE SOURCE: Action2Motion (Guo et al., 2020)
    This class is adapted from the GaussianGRU in the original Action2Motion
    codebase. The core architecture remains unchanged:
    - Linear embedding of inputs
    - Stack of GRU cells for temporal modeling
    - Separate heads for mean (mu) and log variance (logvar)
    - Reparameterization trick for sampling
    
    Changes from original:
    - Added type hints for all methods and parameters
    - Improved docstrings with detailed argument descriptions
    - Modern Python formatting conventions
    
    The original implementation processes sequences timestep-by-timestep and 
    outputs Gaussian distribution parameters at each step.
    
    Args:
        input_size: Input dimension (pose + action + time).
        output_size: Latent dimension.
        hidden_size: GRU hidden dimension.
        n_layers: Number of GRU layers.
        batch_size: Batch size for initialization.
        device: Torch device.
    """
    
    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_size: int,
        n_layers: int,
        batch_size: int,
        device: torch.device,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.device = device
        
        # Embedding layer
        self.embed = nn.Linear(input_size, hidden_size)
        
        # GRU cells
        self.gru = nn.ModuleList([
            nn.GRUCell(hidden_size, hidden_size) for _ in range(n_layers)
        ])
        
        # Output heads
        self.mu_net = nn.Linear(hidden_size, output_size)
        self.logvar_net = nn.Linear(hidden_size, output_size)
        
        self.hidden = self.init_hidden()
    
    def init_hidden(self, num_samples: Optional[int] = None) -> list:
        """Initialize hidden states for all GRU layers.
        
        Args:
            num_samples: Batch size (uses self.batch_size if None).
        
        Returns:
            List of hidden state tensors.
        """
        batch_size = num_samples if num_samples is not None else self.batch_size
        hidden = []
        for i in range(self.n_layers):
            hidden.append(
                torch.zeros(batch_size, self.hidden_size)
                .requires_grad_(False)
                .to(self.device)
            )
        self.hidden = hidden
        return hidden
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for sampling.
        
        Args:
            mu: Mean tensor.
            logvar: Log variance tensor.
        
        Returns:
            Sampled latent vector.
        """
        std = logvar.mul(0.5).exp_()
        eps = std.data.new(std.size()).normal_()
        return eps.mul(std).add_(mu)
    
    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through encoder.
        
        Args:
            inputs: Input tensor of shape (batch, input_size).
        
        Returns:
            Tuple of (z, mu, logvar, h_out):
                - z: Sampled latent of shape (batch, output_size).
                - mu: Mean of shape (batch, output_size).
                - logvar: Log variance of shape (batch, output_size).
                - h_out: Final hidden state of shape (batch, hidden_size).
        """
        # Embed input
        embedded = self.embed(inputs.view(-1, self.input_size))
        h_in = embedded
        
        # Pass through GRU layers
        for i in range(self.n_layers):
            self.hidden[i] = self.gru[i](h_in, self.hidden[i])
            h_in = self.hidden[i]
        
        # Compute Gaussian parameters
        mu = self.mu_net(h_in)
        logvar = self.logvar_net(h_in)
        
        # Sample using reparameterization trick
        z = self.reparameterize(mu, logvar)
        
        return z, mu, logvar, h_in


class DecoderGRU(nn.Module):
    """Recurrent decoder using GRU cells.
    
    ARCHITECTURE SOURCE: Action2Motion (Guo et al., 2020)
    This class is adapted from the DecoderGRU in the original Action2Motion
    codebase. The core architecture remains unchanged:
    - Linear embedding of inputs (latent + conditioning)
    - Stack of GRU cells for temporal modeling
    - Linear output layer for pose reconstruction
    
    Changes from original:
    - Added type hints for all methods and parameters
    - Improved docstrings with detailed argument descriptions
    - Modern Python formatting conventions
    
    Args:
        input_size: Input dimension (pose + action + time + latent).
        output_size: Output pose dimension.
        hidden_size: GRU hidden dimension.
        n_layers: Number of GRU layers.
        batch_size: Batch size for initialization.
        device: Torch device.
    """
    
    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_size: int,
        n_layers: int,
        batch_size: int,
        device: torch.device,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.batch_size = batch_size
        self.n_layers = n_layers
        self.device = device
        
        # Embedding layer
        self.embed = nn.Linear(input_size, hidden_size)
        
        # GRU cells
        self.gru = nn.ModuleList([
            nn.GRUCell(hidden_size, hidden_size) for _ in range(n_layers)
        ])
        
        # Output layer
        self.output = nn.Linear(hidden_size, output_size)
        
        self.hidden = self.init_hidden()
    
    def init_hidden(self, num_samples: Optional[int] = None) -> list:
        """Initialize hidden states for all GRU layers.
        
        Args:
            num_samples: Batch size (uses self.batch_size if None).
        
        Returns:
            List of hidden state tensors.
        """
        batch_size = num_samples if num_samples is not None else self.batch_size
        hidden = []
        for i in range(self.n_layers):
            hidden.append(
                torch.zeros(batch_size, self.hidden_size)
                .requires_grad_(False)
                .to(self.device)
            )
        self.hidden = hidden
        return hidden
    
    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through decoder.
        
        Args:
            inputs: Input tensor of shape (batch, input_size).
        
        Returns:
            Tuple of (output, h_out):
                - output: Decoded output of shape (batch, output_size).
                - h_out: Final hidden state of shape (batch, hidden_size).
        """
        # Embed input
        embedded = self.embed(inputs.view(-1, self.input_size))
        h_in = embedded
        
        # Pass through GRU layers
        for i in range(self.n_layers):
            self.hidden[i] = self.gru[i](h_in, self.hidden[i])
            h_in = self.hidden[i]
        
        return self.output(h_in), h_in


class DecoderGRULie(DecoderGRU):
    """Decoder with Lie algebra parameterization for rotations.
    
    ARCHITECTURE SOURCE: Action2Motion (Guo et al., 2020)
    This class is adapted from the DecoderGRULie in the original Action2Motion
    codebase. The Lie algebra parameterization approach is preserved exactly:
    
    Original design rationale:
    The output is split into two parts to handle different motion components:
    1. Root translation (first 3 dims): Linear output, no constraints
       - Represents global position/translation of the root joint
    2. Rotation parameters (remaining dims): Lie algebra representation
       - Bounded to [-π, π] via tanh activation
       - Additional linear layer (output_lie) for expressiveness
       - Bounded range ensures valid rotation magnitudes
    
    The Lie algebra parameterization (exponential map) provides a continuous
    representation of rotations in SO(3), avoiding gimbal lock and providing
    smooth interpolation properties beneficial for motion generation.
    
    Changes from original:
    - Added type hints for all methods and parameters
    - Improved docstrings with detailed architectural explanations
    - Modern Python formatting conventions
    
    Args:
        input_size: Input dimension.
        output_size: Output pose dimension.
        hidden_size: GRU hidden dimension.
        n_layers: Number of GRU layers.
        batch_size: Batch size.
        device: Torch device.
    """
    
    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_size: int,
        n_layers: int,
        batch_size: int,
        device: torch.device,
    ):
        super().__init__(
            input_size,
            output_size,
            hidden_size,
            n_layers,
            batch_size,
            device,
        )
        
        # Additional layer for Lie parameters
        self.output_lie = nn.Linear(output_size - 3, output_size - 3)
        self.PI = 3.1415926
    
    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with Lie algebra parameterization.
        
        Args:
            inputs: Input tensor of shape (batch, input_size).
        
        Returns:
            Tuple of (output, h_mid):
                - output: Decoded output with Lie params, shape (batch, output_size).
                - h_mid: Final hidden state of shape (batch, hidden_size).
        """
        # Get base output from parent DecoderGRU
        hidden_output, h_mid = super().forward(inputs)
        
        # Split into root translation and Lie parameters
        # [Action2Motion architecture] Root joint has no rotation constraints
        root_trans = hidden_output[..., :3]
        lie_hid = hidden_output[..., 3:]
        
        # Apply Lie parameterization
        # [Action2Motion architecture] Two-stage tanh bounds Lie algebra to [-π, π]
        # Stage 1: tanh bounds to [-1, 1]
        lie_hid = torch.tanh(lie_hid)
        # Stage 2: Additional linear layer + tanh for expressiveness
        lie_out = self.output_lie(lie_hid)
        # Final scaling to [-π, π] for valid rotation magnitudes
        lie_out = torch.tanh(lie_out) * self.PI
        
        # Concatenate root and Lie parameters
        output = torch.cat((root_trans, lie_out), dim=-1)
        
        return output, h_mid


class GaussianMixtureHead(nn.Module):
    """Output head for Gaussian mixture parameters.
    
    NEW COMPONENT (not in Action2Motion)
    This component was added to support SHAP-based explainability with
    coalition analysis. Unlike the single Gaussian output in Action2Motion's
    GaussianGRU, this head outputs a mixture of K Gaussians to better model
    the uncertainty when features are masked.
    
    Produces mixture weights, means, and log variances for K Gaussian
    components in the latent space.
    
    Args:
        in_features: Number of input features.
        latent_dim: Dimension of the latent space.
        num_components: Number of mixture components.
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


class MaskEmbedding(nn.Module):
    """Learned embedding for masked positions.
    
    NEW COMPONENT (not in Action2Motion)
    This component was added to support SHAP-based coalition analysis where
    subsets of input features are masked out. The learned embedding replaces
    masked feature values, allowing the model to distinguish between "missing"
    features (for SHAP) vs. zero-valued features (actual data).
    
    This approach is inspired by masked language modeling (e.g., BERT) but
    adapted for continuous motion data with coalition-based feature masking.
    
    When use_time_conditioning=True, a lightweight learned linear projection of
    the normalised timestep t/(T-1) is added to the base mask token, giving the
    downstream GRU a different signal for each frame even when joints are absent.
    This prevents the GRU from accumulating identical inputs for masked joints
    across all timesteps, which was the root cause of static-looking perturbations.
    The time_proj layer is only created when the flag is True, so existing
    checkpoints (trained without time conditioning) load with strict=True unchanged.
    
    Args:
        embed_dim: Dimension of the embedding.
        use_time_conditioning: If True, add a learned linear projection of the
            normalised timestep to the mask token. Default False.
    """
    
    def __init__(self, embed_dim: int, use_time_conditioning: bool = False):
        super().__init__()
        self.use_time_conditioning = use_time_conditioning
        self.mask_embed = nn.Parameter(torch.zeros(embed_dim))
        nn.init.normal_(self.mask_embed, mean=0, std=0.02)
        if use_time_conditioning:
            self.time_proj = nn.Linear(1, embed_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        time_frac: Optional[float] = None,
    ) -> torch.Tensor:
        """Replace masked positions with learned embedding.
        
        Args:
            x: Input tensor of shape (B, input_size).
            mask: Optional boolean mask of shape (B, input_size).
                  True = keep, False = mask. If None, inferred from -1 values.
            time_frac: Optional normalised timestep in [0, 1] (= t / (T-1)).
                       Only used when use_time_conditioning=True.
        
        Returns:
            Tensor with masked positions replaced.
        """
        if mask is None:
            # Infer mask from -1 values
            mask = (x != -1.0)
        
        # Base mask token, broadcast over batch
        embed = self.mask_embed.unsqueeze(0).expand_as(x)  # (B, input_size)
        
        # Optionally add time-varying offset so masked joints differ each frame
        if self.use_time_conditioning and time_frac is not None:
            t_tensor = torch.full((1, 1), time_frac, device=x.device, dtype=x.dtype)
            embed = embed + self.time_proj(t_tensor)  # (1, input_size) broadcasts over B
        
        # Replace masked positions
        x_masked = torch.where(mask, x, embed)
        
        return x_masked


class MaskedGaussianGRU(nn.Module):
    """Masked recurrent encoder outputting Gaussian mixture.
    
    This encoder extends the Action2Motion GaussianGRU architecture with two
    key modifications for SHAP-based explainability:
    
    1. Mask handling: Uses learned MaskEmbedding to replace masked features,
       enabling coalition-based analysis where subsets of features are ablated.
       
    2. Mixture output: Outputs Gaussian mixture distribution (via GaussianMixtureHead)
       instead of a single Gaussian. This better captures the increased uncertainty
       and multimodality when features are masked.
    
    Architecture components:
    - MaskEmbedding: Replaces masked positions with learned embeddings
    - Embedding + GRU cells: Same as Action2Motion's GaussianGRU
    - GaussianMixtureHead: Outputs K Gaussian components instead of single Gaussian
    
    This enables computing SHAP values by measuring how different feature
    coalitions affect the model's latent representations.
    
    Args:
        input_size: Input dimension (pose + action + time).
        output_size: Latent dimension.
        hidden_size: GRU hidden dimension.
        n_layers: Number of GRU layers.
        batch_size: Batch size for initialization.
        device: Torch device.
        num_components: Number of Gaussian mixture components.
        use_time_conditioning: If True, pass time_frac to MaskEmbedding so the
            mask token varies per timestep. Default False.
    """
    
    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_size: int,
        n_layers: int,
        batch_size: int,
        device: torch.device,
        num_components: int = 2,
        use_time_conditioning: bool = False,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.device = device
        self.num_components = num_components
        
        # Mask embedding (optionally time-conditioned)
        self.mask_embedding = MaskEmbedding(
            embed_dim=input_size,
            use_time_conditioning=use_time_conditioning,
        )
        
        # Embedding layer
        self.embed = nn.Linear(input_size, hidden_size)
        
        # GRU cells
        self.gru = nn.ModuleList([
            nn.GRUCell(hidden_size, hidden_size) for _ in range(n_layers)
        ])
        
        # Gaussian mixture head
        self.gmm_head = GaussianMixtureHead(
            in_features=hidden_size,
            latent_dim=output_size,
            num_components=num_components,
        )
        
        self.hidden = self.init_hidden()
    
    def init_hidden(self, num_samples: Optional[int] = None) -> list:
        """Initialize hidden states for all GRU layers."""
        batch_size = num_samples if num_samples is not None else self.batch_size
        hidden = []
        for i in range(self.n_layers):
            hidden.append(
                torch.zeros(batch_size, self.hidden_size)
                .requires_grad_(False)
                .to(self.device)
            )
        self.hidden = hidden
        return hidden
    
    def forward(
        self,
        inputs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        time_frac: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through masked encoder.
        
        Args:
            inputs: Input tensor of shape (batch, input_size).
                    Masked positions can be marked with -1.
            mask: Optional boolean mask of shape (batch, input_size).
            time_frac: Optional normalised timestep in [0, 1] (= t / (T-1)).
                       Passed to MaskEmbedding when use_time_conditioning=True.
        
        Returns:
            Tuple of (weights, mus, log_vars):
                - weights: Mixture weights of shape (B, K).
                - mus: Means of shape (B, K, latent_dim).
                - log_vars: Log variances of shape (B, K, latent_dim).
        """
        # Apply mask embedding (time_frac used only when use_time_conditioning=True)
        inputs = self.mask_embedding(inputs, mask, time_frac=time_frac)
        
        # Embed input
        embedded = self.embed(inputs.view(-1, self.input_size))
        h_in = embedded
        
        # Pass through GRU layers
        for i in range(self.n_layers):
            self.hidden[i] = self.gru[i](h_in, self.hidden[i])
            h_in = self.hidden[i]
        
        # Get Gaussian mixture parameters
        weights, mus, log_vars = self.gmm_head(h_in)
        
        return weights, mus, log_vars
    
    def sample(
        self,
        inputs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """Sample from the Gaussian mixture distribution.
        
        Args:
            inputs: Input tensor of shape (batch, input_size).
            mask: Optional boolean mask.
            num_samples: Number of samples to draw.
        
        Returns:
            Samples of shape (batch, latent_dim) if num_samples=1,
            else (batch, num_samples, latent_dim).
        """
        weights, mus, log_vars = self.forward(inputs, mask)
        
        B, K, D = mus.shape
        
        # Sample component indices based on mixture weights
        component_indices = torch.multinomial(
            weights, num_samples, replacement=True
        )  # (B, num_samples)
        
        # Gather means and log_vars for sampled components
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


class LieVAE(nn.Module):
    """Lie VAE with recurrent architecture and sequential processing.
    
    NEW COMPONENT (not in Action2Motion)
    This is the main VAE model that orchestrates all components. While it uses
    the Action2Motion encoder/decoder architectures (GaussianGRU, DecoderGRULie),
    it adds a new masked_encoder for SHAP-based explainability.
    
    Architecture:
    From Action2Motion:
    - prior_net: GaussianGRU encoding p(z|x_{<t}, a, t)
    - posterior_net: GaussianGRU encoding q(z|x_t, a, t)  
    - decoder: DecoderGRULie for p(x_t|z, x_{<t}, a, t)
    
    New for SHAP analysis:
    - masked_encoder: MaskedGaussianGRU encoding r(z|x_S, a, t) where S is a
      coalition (subset) of features. This enables computing SHAP values by
      comparing model behavior with different feature subsets.
    
    The prior/posterior/decoder follow the Action2Motion training scheme with
    sequential timestep processing and teacher forcing. The masked_encoder is
    used only during SHAP computation, not during standard training.
    
    Args:
        pose_dim: Pose dimension (e.g., 54 for 18 joints * 3).
        latent_dim: Latent dimension.
        hidden_size: GRU hidden size.
        num_actions: Number of action classes.
        batch_size: Batch size.
        device: Torch device.
        prior_layers: Number of layers in prior network.
        posterior_layers: Number of layers in posterior network.
        decoder_layers: Number of layers in decoder.
        num_components: Number of mixture components in masked encoder.
        use_lie: Whether to use Lie parameterization in decoder.
        time_counter: Whether to use time counter in conditioning.
        use_time_mask: If True, the masked encoder's MaskEmbedding receives the
            normalised timestep so it can produce a different token per frame.
            Default False for backward compatibility with existing checkpoints.
    """
    
    def __init__(
        self,
        pose_dim: int = 54,
        latent_dim: int = 30,
        hidden_size: int = 128,
        num_actions: int = 13,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
        prior_layers: int = 1,
        posterior_layers: int = 1,
        decoder_layers: int = 2,
        num_components: int = 2,
        use_lie: bool = True,
        time_counter: bool = True,
        use_time_mask: bool = False,
    ):
        super().__init__()
        
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.pose_dim = pose_dim
        self.latent_dim = latent_dim
        self.hidden_size = hidden_size
        self.num_actions = num_actions
        self.batch_size = batch_size
        self.device = device
        self.use_lie = use_lie
        self.time_counter = time_counter
        self.use_time_mask = use_time_mask
        
        # Compute input sizes
        # Input = pose + action + (optional) time
        if time_counter:
            self.input_size = pose_dim + num_actions + 1
        else:
            self.input_size = pose_dim + num_actions
        
        self.decoder_input_size = self.input_size + latent_dim
        
        # Prior network: p(z|x_{<t}, a, t)
        self.prior_net = GaussianGRU(
            input_size=self.input_size,
            output_size=latent_dim,
            hidden_size=hidden_size,
            n_layers=prior_layers,
            batch_size=batch_size,
            device=device,
        )
        
        # Posterior network: q(z|x_t, a, t)
        self.posterior_net = GaussianGRU(
            input_size=self.input_size,
            output_size=latent_dim,
            hidden_size=hidden_size,
            n_layers=posterior_layers,
            batch_size=batch_size,
            device=device,
        )
        
        # Decoder: p(x_t|z, x_{<t}, a, t)
        if use_lie:
            self.decoder = DecoderGRULie(
                input_size=self.decoder_input_size,
                output_size=pose_dim,
                hidden_size=hidden_size,
                n_layers=decoder_layers,
                batch_size=batch_size,
                device=device,
            )
        else:
            self.decoder = DecoderGRU(
                input_size=self.decoder_input_size,
                output_size=pose_dim,
                hidden_size=hidden_size,
                n_layers=decoder_layers,
                batch_size=batch_size,
                device=device,
            )
        
        # Masked encoder: r(z|x_S, a, t)
        self.masked_encoder = MaskedGaussianGRU(
            input_size=self.input_size,
            output_size=latent_dim,
            hidden_size=hidden_size,
            n_layers=posterior_layers,
            batch_size=batch_size,
            device=device,
            num_components=num_components,
            use_time_conditioning=use_time_mask,
        )
    
    def init_hidden(self, num_samples: Optional[int] = None):
        """Initialize hidden states for all networks."""
        self.prior_net.init_hidden(num_samples)
        self.posterior_net.init_hidden(num_samples)
        self.decoder.init_hidden(num_samples)
        self.masked_encoder.init_hidden(num_samples)
    
    def to(self, device: torch.device):
        """Move model to device."""
        super().to(device)
        self.device = device
        # Update device in submodules
        self.prior_net.device = device
        self.posterior_net.device = device
        self.decoder.device = device
        self.masked_encoder.device = device
        return self

    def forward(
        self,
        data: torch.Tensor,
        cate_one_hot: torch.Tensor,
        batch_masks: Optional[List] = None,
        use_kl_qr: bool = False,
        use_model_pred: bool = False,
        skip_prob: float = 0.0,
    ) -> Dict:
        """Full recurrent forward pass over a motion sequence.

        Processes a batch of motion sequences timestep-by-timestep through the
        prior network, posterior network, and decoder, mirroring the Action2Motion
        training scheme. Optionally runs the masked encoder for SHAP KL
        regularisation (the KL-QR term).

        Two operating modes, selected by ``use_model_pred``:

        * **Teacher-forced** (``use_model_pred=False``): the ground-truth frame
          ``data[:, t]`` is fed back as the autoregressive context for the next
          step. Used during reconstruction evaluation and in ``generate_reconstructions``.
        * **Autoregressive** (``use_model_pred=True``): the model's own prediction
          ``x_pred`` is fed back. Used during validation to measure free-running
          quality.

        During training both modes can appear within a single epoch according to
        ``tf_ratio`` (chosen once per batch before calling ``forward``).

        Args:
            data: Ground-truth motion sequence of shape ``(B, T, D)`` where
                ``B`` is batch size, ``T`` is sequence length, and ``D`` is
                pose dimension (num_joints * 3).
            cate_one_hot: Action one-hot vectors of shape ``(B, num_actions)``.
            batch_masks: Per-sample masking information for the KL-QR branch,
                a list of length ``B``. Each element is one of:

                * A boolean ``Tensor`` of shape ``(num_joints,)`` — spatial mask
                  applied at every timestep (``True`` = keep joint).
                * ``('temporal', strategy)`` — temporal-only mask where
                  ``strategy`` is ``'first_third'``, ``'second_third'``, or
                  ``'third_third'``. All joints kept; masking activates only in
                  the specified temporal window.
                * ``('spatiotemporal', spatial_mask, temporal_half)`` — combined
                  spatial mask activated only in the specified half
                  (``'first_half'`` or ``'second_half'``).

                Ignored when ``use_kl_qr=False``. Pass ``None`` to skip the
                masked-encoder branch entirely.
            use_kl_qr: If ``True`` and ``batch_masks`` is not ``None``, run the
                masked encoder and collect per-timestep KL-QR terms in the
                returned ``kl_qr_list``. Default ``False``.
            use_model_pred: If ``True``, use the decoder's own output as the
                autoregressive prior input for the next timestep (free-running).
                If ``False``, use the ground-truth frame (teacher-forced).
                Default ``False``.
            skip_prob: Probability of randomly skipping a timestep for loss
                computation. The skip flag is stored in ``skips`` so the caller
                can exclude skipped steps from the loss. ``0.0`` disables
                skipping. Default ``0.0``.

        Returns:
            A dict with the following keys, each containing a list of length T:

            * ``'reconstructions'``: ``List[Tensor(B, D)]`` — decoder outputs.
              Retains gradients; detach before MPJPE or other no-grad metrics.
            * ``'mus'``: ``List[Tensor(B, latent_dim)]`` — posterior means
              ``q(z | x_t, a, t)``.
            * ``'logvars'``: ``List[Tensor(B, latent_dim)]`` — posterior log
              variances.
            * ``'mu_ps'``: ``List[Tensor(B, latent_dim)]`` — prior means
              ``p(z | x_{<t}, a, t)``.
            * ``'logvar_ps'``: ``List[Tensor(B, latent_dim)]`` — prior log
              variances.
            * ``'skips'``: ``List[bool]`` — ``True`` when the timestep was
              randomly skipped; the caller should exclude skipped steps from
              reconstruction and KLD losses.
            * ``'kl_qr_list'``: ``List[Tensor]`` — one scalar KL-QR term per
              non-skipped timestep (empty list when ``use_kl_qr=False`` or
              ``batch_masks`` is ``None``).
        """
        B, T, pose_dim = data.shape
        device = data.device

        # ------------------------------------------------------------------
        # Stage 1: Initialise autoregressive state
        # prior_vec represents the "previous frame" context fed to prior_net
        # and the decoder. At t=0 there is no previous frame, so we start
        # from an all-zeros vector — the model learns to interpret this as
        # the beginning-of-sequence signal.
        # ------------------------------------------------------------------
        prior_vec = torch.zeros((B, pose_dim), device=device, requires_grad=False)

        # Output accumulators — one entry appended per timestep.
        reconstructions: List[torch.Tensor] = []
        mus: List[torch.Tensor] = []
        logvars: List[torch.Tensor] = []
        mu_ps: List[torch.Tensor] = []
        logvar_ps: List[torch.Tensor] = []
        skips: List[bool] = []
        kl_qr_list: List[torch.Tensor] = []

        for t in range(T):

            # --------------------------------------------------------------
            # Stage 2: Build the conditioning vector [action | (optional) time]
            # The action one-hot tells the model which activity class to
            # generate. When time_counter=True, a normalised scalar t/(T-1)
            # is appended so the GRU knows its position in the sequence
            # (avoids the need for positional encodings). Both prior_net and
            # posterior_net receive the same condition_vec.
            # --------------------------------------------------------------
            condition_vec = cate_one_hot
            if self.time_counter:
                time_counter = t / (T - 1) if T > 1 else 0.0
                time_counter_vec = torch.full(
                    (B, 1), time_counter, device=device, requires_grad=False
                )
                condition_vec = torch.cat([cate_one_hot, time_counter_vec], dim=1)

            # --------------------------------------------------------------
            # Stage 3: Posterior network  —  q(z | x_t, a, t)
            # posterior_net encodes the "true" latent given the current
            # observed frame x_t. During training, the KL divergence between
            # q and p drives the prior to match the posterior over time, which
            # is the VRNN training objective from Chung et al. (2015) and
            # adopted by Action2Motion. We feed [data[:, t] | condition_vec].
            #
            # IMPORTANT — call order: posterior_net is intentionally called
            # BEFORE prior_net so that the reparameterization RNG draws happen
            # in the same sequence as the original training loop. Swapping the
            # order would change z_t and make reconstructions differ even
            # though mu/logvar are deterministic.
            # --------------------------------------------------------------
            h_posterior = torch.cat([data[:, t], condition_vec], dim=1)
            z_t, mu, logvar, _ = self.posterior_net(h_posterior)

            # --------------------------------------------------------------
            # Stage 4: Prior network  —  p(z | x_{<t}, a, t)
            # prior_net encodes the expected latent distribution given only
            # information available at generation time: the previously decoded
            # (or ground-truth) frame and the conditioning signal. This is the
            # distribution used at *inference* time when no ground-truth is
            # available. We feed [prior_vec | condition_vec].
            # --------------------------------------------------------------
            h_prior = torch.cat([prior_vec, condition_vec], dim=1)
            _, mu_p, logvar_p, _ = self.prior_net(h_prior)

            # --------------------------------------------------------------
            # Stage 5: Decoder  —  p(x_t | z, x_{<t}, a, t)
            # The decoder receives the prior context h_prior concatenated with
            # the posterior sample z_t. It predicts the pose at the current
            # timestep. Using z_t (from the posterior) during training means
            # the decoder sees the information-rich latent; using z_t from
            # prior_net at inference time gives the generative model.
            # DecoderGRULie applies a two-stage tanh to bound rotation params
            # to [-π, π] via the Lie algebra parameterisation.
            # --------------------------------------------------------------
            h_decoder = torch.cat([h_prior, z_t], dim=1)
            x_pred, _ = self.decoder(h_decoder)

            # --------------------------------------------------------------
            # Stage 6: Masked encoder  —  KL-QR branch (SHAP regularisation)
            # r(z | x_S, a, t) encodes the latent distribution achievable
            # from a *coalition* S (subset) of joints. Minimising
            # KL(q || r) during training forces the posterior to stay close
            # to what the masked encoder can produce, making the learned
            # representation robust to feature absence — a prerequisite for
            # valid SHAP values on the data manifold (Frye et al., 2021).
            #
            # batch_masks[b] describes which joints/timesteps are visible
            # for sample b (three formats — see docstring). We resolve each
            # per-sample mask for the current timestep t, build a batched
            # (B, V, 3) masked frame, pass it through masked_encoder, and
            # compute the KL divergence against the posterior.
            # --------------------------------------------------------------
            if use_kl_qr and batch_masks is not None:
                num_joints_v = pose_dim // 3

                # TODO: instead of making pre-determined masks, can we instead use the 
                # sequence to compute correlated groups of joints and use those as masks?
                # TODO: can we derive the masks from a hypergraph of joint membership? Some
                # hyperedges being anatomical and some being functional?

                # keep[b, j] = True means joint j is visible for sample b at
                # this timestep. Initialise to all-keep, then apply mask logic.
                keep = torch.ones(B, num_joints_v, dtype=torch.bool, device=device)
                for b in range(B):
                    mask_info = batch_masks[b]
                    temporal_mask_active = True
                    if isinstance(mask_info, tuple):
                        if mask_info[0] == 'temporal':
                            # Pure temporal: mask activates only in the
                            # specified third of the sequence; joint pattern
                            # stays fully visible (keep[b] remains True).
                            strategy = mask_info[1]
                            if strategy == 'first_third':
                                temporal_mask_active = (t < T // 3)
                            elif strategy == 'second_third':
                                temporal_mask_active = (T // 3 <= t < 2 * T // 3)
                            else:  # 'third_third'
                                temporal_mask_active = (t >= 2 * T // 3)
                            # temporal-only: keep all joints (keep[b] stays True)
                        elif mask_info[0] == 'spatiotemporal':
                            # Combined: spatial pattern applied only in the
                            # specified half of the sequence.
                            spatial_mask = mask_info[1]
                            temporal_half = mask_info[2]
                            if temporal_half == 'first_half':
                                temporal_mask_active = (t < T // 2)
                            else:
                                temporal_mask_active = (t >= T // 2)
                            if temporal_mask_active:
                                keep[b] = spatial_mask
                    else:
                        # Spatial-only mask: same joint pattern for all t.
                        if temporal_mask_active:
                            keep[b] = mask_info

                # Build masked frame: joints where keep=False are replaced
                # with -1. MaskEmbedding in masked_encoder will substitute
                # learned embeddings for these sentinel values.
                x_t = data[:, t].view(B, num_joints_v, 3)
                x_t_masked_batch = x_t.clone()
                x_t_masked_batch[~keep.unsqueeze(-1).expand(-1, -1, 3)] = -1.0
                x_t_masked_batch = x_t_masked_batch.view(B, pose_dim)

                # Forward through masked encoder, passing normalised timestep
                # so the mask token can vary per frame when use_time_mask=True.
                h_masked = torch.cat([x_t_masked_batch, condition_vec], dim=1)
                time_frac = t / (T - 1) if T > 1 else 0.0
                weights_r, mus_r, logvars_r = self.masked_encoder(
                    h_masked, time_frac=time_frac
                )

                # KL(q || r): Monte-Carlo estimate via kl_gaussian_mixture.
                kl_qr = kl_gaussian_mixture(
                    mu, logvar,
                    weights_r, mus_r, logvars_r,
                    reduction='mean',
                )
                kl_qr_list.append(kl_qr)

            # --------------------------------------------------------------
            # Stage 7: Skip logic
            # With probability skip_prob, this timestep is flagged so the
            # caller can exclude it from the MSE and KLD loss accumulation.
            # Skipping random frames acts as a regulariser during training and
            # is disabled (skip_prob=0) at validation and inference time.
            # --------------------------------------------------------------
            is_skip = random.random() < skip_prob

            reconstructions.append(x_pred)
            mus.append(mu)
            logvars.append(logvar)
            mu_ps.append(mu_p)
            logvar_ps.append(logvar_p)
            skips.append(is_skip)

            # --------------------------------------------------------------
            # Stage 8: Autoregressive update — select next prior_vec
            # Teacher-forced (use_model_pred=False): feed back the ground-
            # truth frame. Prevents error accumulation during training and
            # gives clean reconstruction quality estimates.
            # Autoregressive (use_model_pred=True): feed back the model's
            # own prediction, simulating free-running generation. Used during
            # validation to measure realistic generation quality.
            # --------------------------------------------------------------
            if use_model_pred:
                prior_vec = x_pred
            else:
                prior_vec = data[:, t]

        return {
            'reconstructions': reconstructions,
            'mus': mus,
            'logvars': logvars,
            'mu_ps': mu_ps,
            'logvar_ps': logvar_ps,
            'skips': skips,
            'kl_qr_list': kl_qr_list,
        }
