"""Temporal GCN Encoder for skeleton sequences.

This module implements the encoder q_φ(z|x) which maps skeleton sequences
to a diagonal Gaussian distribution in latent space.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from ..graph.ntu_rgb_d import Graph


class TCNBlock(nn.Module):
    """Temporal Convolutional Network block with residual connection.
    
    Applies 1D convolution along the temporal dimension with optional
    stride for downsampling.
    
    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Size of the temporal convolution kernel.
        stride: Stride for temporal downsampling. Default: 1.
        dilation: Dilation factor for the convolution. Default: 1.
        dropout: Dropout probability. Default: 0.0.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 9,
        stride: int = 1,
        dilation: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        padding = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=(kernel_size, 1),
                stride=(stride, 1),
                padding=(padding, 0),
                dilation=(dilation, 1),
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        
        # Residual connection
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (N, C, T, V).
            
        Returns:
            Output tensor of shape (N, C_out, T//stride, V).
        """
        return F.relu(self.conv(x) + self.residual(x))


class SpatialGCNBlock(nn.Module):
    """Spatial Graph Convolutional Network block.
    
    Applies graph convolution over the skeleton joints using the
    adjacency matrix from NTU RGB+D skeleton structure.
    
    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        adj_matrix: Adjacency matrix of shape (num_nodes, num_nodes).
        dropout: Dropout probability. Default: 0.0.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        adj_matrix: torch.Tensor,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.register_buffer("adj", adj_matrix)
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        # Learnable edge importance weights
        self.edge_importance = nn.Parameter(torch.ones_like(adj_matrix))
        
        # Residual connection
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (N, C, T, V).
            
        Returns:
            Output tensor of shape (N, C_out, T, V).
        """
        # Apply weighted adjacency
        adj = self.adj * self.edge_importance
        
        # Normalize adjacency matrix
        adj = adj + torch.eye(adj.size(0), device=adj.device)
        degree = adj.sum(dim=1)
        degree_inv_sqrt = degree.pow(-0.5)
        degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0
        adj_norm = degree_inv_sqrt.unsqueeze(1) * adj * degree_inv_sqrt.unsqueeze(0)
        
        # Graph convolution: X' = A @ X @ W
        # x: (N, C, T, V) -> (N, C, T, V)
        N, C, T, V = x.shape
        x_gcn = torch.einsum('nctv,vw->nctw', x, adj_norm)
        x_gcn = self.conv(x_gcn)
        x_gcn = self.bn(x_gcn)
        x_gcn = self.dropout(x_gcn)
        
        return F.relu(x_gcn + self.residual(x))


class STGCNBlock(nn.Module):
    """Spatio-Temporal Graph Convolutional Block.
    
    Combines spatial GCN and temporal TCN in sequence.
    
    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        adj_matrix: Adjacency matrix for spatial graph convolution.
        stride: Temporal stride for downsampling. Default: 1.
        dropout: Dropout probability. Default: 0.0.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        adj_matrix: torch.Tensor,
        stride: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.gcn = SpatialGCNBlock(in_channels, out_channels, adj_matrix, dropout)
        self.tcn = TCNBlock(out_channels, out_channels, stride=stride, dropout=dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (N, C, T, V).
            
        Returns:
            Output tensor of shape (N, C_out, T//stride, V).
        """
        return self.tcn(self.gcn(x))


class TemporalGCNEncoder(nn.Module):
    """Temporal Graph Convolutional Network Encoder.
    
    Encodes skeleton sequences into a diagonal Gaussian distribution
    in latent space. The encoder uses a stack of ST-GCN blocks followed
    by global pooling and fully connected layers.
    
    Architecture:
        Input: (B, C=3, T=64, V=25, M=2) skeleton sequence
        -> Reshape to (B*M, C, T, V)
        -> ST-GCN blocks with temporal downsampling
        -> Global average pooling over T and V
        -> FC layers -> mu, log_var of shape (B, latent_dim)
    
    Args:
        in_channels: Number of input channels (3 for xyz coordinates). Default: 3.
        latent_dim: Dimension of the latent space. Default: 16.
        hidden_dim: Hidden dimension for ST-GCN blocks. Default: 128.
        num_gcn_layers: Number of ST-GCN blocks. Default: 4.
        num_joints: Number of skeleton joints. Default: 25.
        num_persons: Maximum number of persons per frame. Default: 2.
        dropout: Dropout probability. Default: 0.0.
    
    Example:
        >>> encoder = TemporalGCNEncoder(latent_dim=16)
        >>> x = torch.randn(4, 3, 64, 25, 2)  # (B, C, T, V, M)
        >>> mu, log_var = encoder(x)
        >>> mu.shape
        torch.Size([4, 16])
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        latent_dim: int = 16,
        hidden_dim: int = 128,
        num_gcn_layers: int = 4,
        num_joints: int = 25,
        num_persons: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_joints = num_joints
        self.num_persons = num_persons
        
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
        
        # Global pooling and projection to latent space
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # FC layers for mu and log_var
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode skeleton sequence to latent distribution parameters.
        
        Args:
            x: Input skeleton sequence of shape (B, C, T, V, M).
               - B: Batch size
               - C: Channels (3 for xyz)
               - T: Temporal frames (64)
               - V: Number of joints (25)
               - M: Number of persons (2)
        
        Returns:
            Tuple of (mu, log_var):
                - mu: Mean of the latent distribution, shape (B, latent_dim).
                - log_var: Log variance of the latent distribution, shape (B, latent_dim).
        """
        B, C, T, V, M = x.shape
        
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
        
        # Global pooling: (B*M, C, T', V) -> (B*M, C, 1, 1) -> (B*M, C)
        x = self.pool(x).squeeze(-1).squeeze(-1)
        
        # Reshape back: (B*M, C) -> (B, M, C)
        x = x.view(B, M, -1)
        
        # For single person (M=1), squeeze the person dimension
        # For multi-person (M>1), average over persons for backward compatibility
        if M == 1:
            x = x.squeeze(1)  # (B, M=1, C) -> (B, C)
        else:
            x = x.mean(dim=1)  # (B, M, C) -> (B, C)
        
        # Project to latent space
        mu = self.fc_mu(x)
        log_var = self.fc_logvar(x)
        
        return mu, log_var
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Alias for forward method.
        
        Args:
            x: Input skeleton sequence of shape (B, C, T, V, M).
            
        Returns:
            Tuple of (mu, log_var).
        """
        return self.forward(x)
