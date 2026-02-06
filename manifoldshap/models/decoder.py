"""Temporal GCN Decoder for skeleton sequence reconstruction.

This module implements the decoder p_θ(x|z) which maps latent vectors
to skeleton sequences as a product of per-joint distributions.
"""

from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..graph.ntu_rgb_d import Graph


class TransposeTCNBlock(nn.Module):
    """Transposed Temporal Convolutional Network block for upsampling.
    
    Applies transposed 1D convolution along the temporal dimension
    for temporal upsampling.
    
    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Size of the temporal convolution kernel.
        stride: Stride for temporal upsampling. Default: 1.
        dropout: Dropout probability. Default: 0.0.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 9,
        stride: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        if stride > 1:
            # Transposed convolution for upsampling
            padding = (kernel_size - 1) // 2
            output_padding = stride - 1
            self.conv = nn.Sequential(
                nn.ConvTranspose2d(
                    in_channels,
                    out_channels,
                    kernel_size=(kernel_size, 1),
                    stride=(stride, 1),
                    padding=(padding, 0),
                    output_padding=(output_padding, 0),
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
        else:
            # Regular convolution when stride is 1
            padding = (kernel_size - 1) // 2
            self.conv = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=(kernel_size, 1),
                    stride=(1, 1),
                    padding=(padding, 0),
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
        
        self.stride = stride
        
        # Residual connection
        if in_channels != out_channels or stride != 1:
            if stride > 1:
                self.residual = nn.Sequential(
                    nn.ConvTranspose2d(
                        in_channels, out_channels,
                        kernel_size=(1, 1),
                        stride=(stride, 1),
                        output_padding=(stride - 1, 0),
                    ),
                    nn.BatchNorm2d(out_channels),
                )
            else:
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
            Output tensor of shape (N, C_out, T*stride, V).
        """
        return F.relu(self.conv(x) + self.residual(x))


class SpatialGCNDecBlock(nn.Module):
    """Spatial Graph Convolutional Network block for decoder.
    
    Similar to the encoder's SpatialGCNBlock but designed for the
    decoder pathway.
    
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
        
        # Graph convolution
        N, C, T, V = x.shape
        x_gcn = torch.einsum('nctv,vw->nctw', x, adj_norm)
        x_gcn = self.conv(x_gcn)
        x_gcn = self.bn(x_gcn)
        x_gcn = self.dropout(x_gcn)
        
        return F.relu(x_gcn + self.residual(x))


class STGCNDecBlock(nn.Module):
    """Spatio-Temporal Graph Convolutional Decoder Block.
    
    Combines temporal upsampling TCN and spatial GCN for decoder.
    
    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        adj_matrix: Adjacency matrix for spatial graph convolution.
        stride: Temporal stride for upsampling. Default: 1.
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
        
        self.tcn = TransposeTCNBlock(in_channels, out_channels, stride=stride, dropout=dropout)
        self.gcn = SpatialGCNDecBlock(out_channels, out_channels, adj_matrix, dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (N, C, T, V).
            
        Returns:
            Output tensor of shape (N, C_out, T*stride, V).
        """
        return self.gcn(self.tcn(x))


class TemporalGCNDecoder(nn.Module):
    """Temporal Graph Convolutional Network Decoder.
    
    Decodes latent vectors into skeleton sequences. The decoder uses
    fully connected layers followed by a stack of ST-GCN decoder blocks
    with temporal upsampling.
    
    The output is modeled as a product distribution over joints:
        p_θ(x|z) = ∏_i p_θ(x_i|z)
    
    where each joint distribution is Gaussian with predicted mean and
    fixed variance.
    
    Architecture:
        Input: z of shape (B, latent_dim)
        -> FC layers -> (B, hidden_dim * num_joints)
        -> Reshape to (B*M, hidden_dim, T_init, V)
        -> ST-GCN decoder blocks with temporal upsampling
        -> Output projection -> (B, C=3, T=64, V=25, M=2)
    
    Args:
        latent_dim: Dimension of the latent space. Default: 16.
        out_channels: Number of output channels (3 for xyz). Default: 3.
        hidden_dim: Hidden dimension for ST-GCN blocks. Default: 128.
        num_gcn_layers: Number of ST-GCN blocks. Default: 4.
        temporal_frames: Number of output temporal frames. Default: 64.
        num_joints: Number of skeleton joints. Default: 25.
        num_persons: Maximum number of persons per frame. Default: 2.
        dropout: Dropout probability. Default: 0.0.
    
    Example:
        >>> decoder = TemporalGCNDecoder(latent_dim=16)
        >>> z = torch.randn(4, 16)  # (B, latent_dim)
        >>> x_recon = decoder(z)
        >>> x_recon.shape
        torch.Size([4, 3, 64, 25, 2])
    """
    
    def __init__(
        self,
        latent_dim: int = 16,
        out_channels: int = 3,
        hidden_dim: int = 128,
        num_gcn_layers: int = 4,
        temporal_frames: int = 64,
        num_joints: int = 25,
        num_persons: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim
        self.temporal_frames = temporal_frames
        self.num_joints = num_joints
        self.num_persons = num_persons
        
        # Build adjacency matrix from NTU skeleton graph
        graph = Graph(labeling_mode='spatial')
        adj = torch.tensor(graph.A.sum(axis=0), dtype=torch.float32)
        self.register_buffer("adj", adj)
        
        # Initial temporal size (before upsampling)
        # We'll upsample by 2 twice, so start with T/4
        self.init_temporal = temporal_frames // 4  # 16 for T=64
        
        # FC layers to expand latent to spatial-temporal representation
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim * 2, hidden_dim * self.init_temporal * num_joints),
            nn.ReLU(inplace=True),
        )
        
        # ST-GCN decoder blocks with progressive channel reduction
        self.layers = nn.ModuleList()
        
        # Dynamically create channel progression based on num_gcn_layers
        # Strategy: Start at hidden_dim, gradually reduce to out_channels
        if num_gcn_layers == 1:
            channels = [hidden_dim, out_channels]
            strides = [2]
        elif num_gcn_layers == 2:
            channels = [hidden_dim, hidden_dim // 2, out_channels]
            strides = [2, 2]
        elif num_gcn_layers == 3:
            channels = [hidden_dim, hidden_dim, hidden_dim // 2, out_channels]
            strides = [2, 1, 2]
        else:  # num_gcn_layers >= 4
            # For 4+ layers: hidden_dim -> hidden_dim -> hidden_dim -> hidden_dim//2 -> out_channels
            channels = [hidden_dim] * (num_gcn_layers - 1) + [hidden_dim // 2, out_channels]
            # Distribute temporal upsampling: upsample at first and middle layers
            strides = []
            for i in range(num_gcn_layers):
                if i == 0 or i == num_gcn_layers // 2:
                    strides.append(2)  # Temporal upsampling
                else:
                    strides.append(1)  # No upsampling
        
        for i in range(num_gcn_layers):
            is_last = (i == num_gcn_layers - 1)
            self.layers.append(
                STGCNDecBlock(
                    channels[i],
                    channels[i + 1],
                    adj,
                    stride=strides[i],
                    dropout=dropout if not is_last else 0.0,
                )
            )
        
        # Output projection to ensure correct output channels
        self.out_proj = nn.Conv2d(channels[-1], out_channels, kernel_size=1)
        
        # Output batch normalization
        self.bn_out = nn.BatchNorm1d(out_channels * num_joints)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector to skeleton sequence.
        
        Args:
            z: Latent vector of shape (B, latent_dim).
        
        Returns:
            Reconstructed skeleton sequence of shape (B, C, T, V, M).
                - B: Batch size
                - C: Channels (3 for xyz)
                - T: Temporal frames (64)
                - V: Number of joints (25)
                - M: Number of persons (2)
        """
        B = z.shape[0]
        
        # Expand latent to spatial-temporal representation
        x = self.fc(z)  # (B, hidden_dim * init_temporal * num_joints)
        
        # Reshape to (B, hidden_dim, init_temporal, num_joints)
        x = x.view(B, self.hidden_dim, self.init_temporal, self.num_joints)
        
        # Apply ST-GCN decoder blocks
        for layer in self.layers:
            x = layer(x)
        
        # Project to output channels
        x = self.out_proj(x)  # (B, out_channels, T, V)
        
        # Ensure temporal dimension is correct
        if x.shape[2] != self.temporal_frames:
            x = F.interpolate(x, size=(self.temporal_frames, self.num_joints), mode='bilinear', align_corners=False)
        
        # Output normalization
        N, C, T, V = x.shape
        x_bn = x.permute(0, 2, 1, 3).contiguous()  # (N, T, C, V)
        x_bn = x_bn.view(N * T, C * V)
        x_bn = self.bn_out(x_bn)
        x_bn = x_bn.view(N, T, C, V)
        x = x_bn.permute(0, 2, 1, 3).contiguous()  # (N, C, T, V)
        
        # Expand for multiple persons: (B, C, T, V) -> (B, C, T, V, M)
        x = x.unsqueeze(-1).expand(-1, -1, -1, -1, self.num_persons)
        
        return x
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Alias for forward method.
        
        Args:
            z: Latent vector of shape (B, latent_dim).
            
        Returns:
            Reconstructed skeleton sequence of shape (B, C, T, V, M).
        """
        return self.forward(z)
    
    def get_distribution_params(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get parameters of the output distribution.
        
        The decoder models p_θ(x|z) as a product of Gaussians with
        predicted mean and fixed variance.
        
        Args:
            z: Latent vector of shape (B, latent_dim).
            
        Returns:
            Tuple of (mu, log_var):
                - mu: Mean of output distribution, shape (B, C, T, V, M).
                - log_var: Log variance (fixed to 0 for unit variance).
        """
        mu = self.forward(z)
        log_var = torch.zeros_like(mu)
        return mu, log_var
