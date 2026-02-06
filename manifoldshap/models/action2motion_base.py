"""Action-2-Motion base components.

This module contains the core GRU-based encoder and decoder components
from the Action-2-Motion architecture. These are extracted from the original
inline implementation to support modular imports.

Components:
- GaussianGRU: Recurrent encoder outputting Gaussian distribution parameters
- DecoderGRU: Basic recurrent decoder
- DecoderGRULie: Decoder with Lie algebra parameterization for rotations

Attribution:
Based on Action-2-Motion: Conditional Motion Generation from Action Labels
"""

from typing import Tuple, Optional

import torch
import torch.nn as nn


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
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for sampling."""
        std = logvar.mul(0.5).exp_()
        eps = std.data.new(std.size()).normal_()
        return eps.mul(std).add_(mu)
    
    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through encoder."""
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
    """Recurrent decoder using GRU cells."""
    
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
    
    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through decoder."""
        # Embed input
        embedded = self.embed(inputs.view(-1, self.input_size))
        h_in = embedded
        
        # Pass through GRU layers
        for i in range(self.n_layers):
            self.hidden[i] = self.gru[i](h_in, self.hidden[i])
            h_in = self.hidden[i]
        
        return self.output(h_in), h_in


class DecoderGRULie(DecoderGRU):
    """Decoder with Lie algebra parameterization for rotations."""
    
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
        """Forward pass with Lie algebra parameterization."""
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
