"""Lie VAE with GRU-based recurrent architecture.

This module implements a recurrent VAE following the action-to-motion architecture
with Lie algebra parameterization for rotation outputs. It includes:
- GaussianGRU: Recurrent encoder outputting Gaussian distribution
- DecoderGRULie: Recurrent decoder with Lie algebra for rotations
- MaskedGaussianGRU: Masked encoder for coalition-based SHAP
- LieVAE: Full VAE model with sequential processing
"""

from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianGRU(nn.Module):
    """Recurrent Gaussian encoder using GRU cells.
    
    Processes sequences timestep-by-timestep and outputs Gaussian
    distribution parameters at each step.
    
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
    
    The output is split into:
    - First 3 dimensions: root translation (linear)
    - Remaining dimensions: Lie algebra parameters (tanh * π)
    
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
        # Get base output
        hidden_output, h_mid = super().forward(inputs)
        
        # Split into root translation and Lie parameters
        root_trans = hidden_output[..., :3]
        lie_hid = hidden_output[..., 3:]
        
        # Apply Lie parameterization
        lie_hid = torch.tanh(lie_hid)
        lie_out = self.output_lie(lie_hid)
        lie_out = torch.tanh(lie_out) * self.PI
        
        # Concatenate root and Lie parameters
        output = torch.cat((root_trans, lie_out), dim=-1)
        
        return output, h_mid


class GaussianMixtureHead(nn.Module):
    """Output head for Gaussian mixture parameters.
    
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
    
    Replaces masked values (e.g., -1) with a learnable embedding.
    
    Args:
        embed_dim: Dimension of the embedding.
    """
    
    def __init__(self, embed_dim: int):
        super().__init__()
        self.mask_embed = nn.Parameter(torch.zeros(embed_dim))
        nn.init.normal_(self.mask_embed, mean=0, std=0.02)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Replace masked positions with learned embedding.
        
        Args:
            x: Input tensor of shape (B, input_size).
            mask: Optional boolean mask of shape (B, input_size).
                  True = keep, False = mask. If None, inferred from -1 values.
        
        Returns:
            Tensor with masked positions replaced.
        """
        if mask is None:
            # Infer mask from -1 values
            mask = (x != -1.0)
        
        # Create embedding tensor
        embed = self.mask_embed.unsqueeze(0).expand_as(x)
        
        # Replace masked positions
        x_masked = torch.where(mask, x, embed)
        
        return x_masked


class MaskedGaussianGRU(nn.Module):
    """Masked recurrent encoder outputting Gaussian mixture.
    
    Similar to GaussianGRU but:
    1. Handles masked inputs using learned mask embeddings
    2. Outputs Gaussian mixture distribution instead of single Gaussian
    
    Args:
        input_size: Input dimension (pose + action + time).
        output_size: Latent dimension.
        hidden_size: GRU hidden dimension.
        n_layers: Number of GRU layers.
        batch_size: Batch size for initialization.
        device: Torch device.
        num_components: Number of Gaussian mixture components.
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
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.device = device
        self.num_components = num_components
        
        # Mask embedding
        self.mask_embedding = MaskEmbedding(embed_dim=input_size)
        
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through masked encoder.
        
        Args:
            inputs: Input tensor of shape (batch, input_size).
                    Masked positions can be marked with -1.
            mask: Optional boolean mask of shape (batch, input_size).
        
        Returns:
            Tuple of (weights, mus, log_vars):
                - weights: Mixture weights of shape (B, K).
                - mus: Means of shape (B, K, latent_dim).
                - log_vars: Log variances of shape (B, K, latent_dim).
        """
        # Apply mask embedding
        inputs = self.mask_embedding(inputs, mask)
        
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
    
    This model combines:
    - prior_net: GaussianGRU (p(z|x_{<t}, a, t))
    - posterior_net: GaussianGRU (q(z|x_t, a, t))
    - decoder: DecoderGRULie (p(x_t|z, x_{<t}, a, t))
    - masked_encoder: MaskedGaussianGRU (r(z|x_S, a, t))
    
    Training uses sequential timestep processing with teacher forcing.
    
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
