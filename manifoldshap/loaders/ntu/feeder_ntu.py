"""NTU RGB+D 60 Dataset Feeder with Action Labels.

This module provides a PyTorch Dataset for loading NTU60 skeleton data
with action labels for training action-conditioned models like ACTOR.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional, List


class Feeder(Dataset):
    """NTU RGB+D 60 Dataset Feeder.
    
    Loads skeleton sequences with action labels from NTU60 .npz files.
    Supports data augmentation and preprocessing for action-conditioned VAE models.
    
    Args:
        data_path: Path to NTU60_CS.npz file.
        split: 'train' or 'test' split.
        window_size: Target number of temporal frames (default: 60).
        random_rot: Apply random rotation augmentation (default: True).
        p_interval: Temporal crop ratio interval [min, max] (default: [0.5, 1.0]).
        debug: Use only first 100 samples for debugging (default: False).
    
    Returns:
        Tuple of (data, label, index):
            - data: Skeleton sequence of shape (C, T, V, M) where C=3, T=window_size, V=25, M=1
            - label: Action class label (0-59 for NTU60)
            - index: Sample index
    """
    
    def __init__(
        self,
        data_path: str,
        split: str = 'train',
        window_size: int = 60,
        random_rot: bool = True,
        p_interval: Optional[List[float]] = None,
        debug: bool = False,
    ):
        super().__init__()
        
        self.data_path = data_path
        self.split = split
        self.window_size = window_size
        self.random_rot = random_rot
        self.p_interval = p_interval if p_interval is not None else [0.5, 1.0]
        self.debug = debug
        
        self.load_data()
        
        if self.debug:
            self.data = self.data[:100]
            self.label = self.label[:100]
    
    def load_data(self):
        """Load data from .npz file."""
        npz_data = np.load(self.data_path)
        
        if self.split == 'train':
            # Load training data: (N, T=300, V*M*C=150)
            data = npz_data['x_train']
            # Extract labels from one-hot encoding: (N, 60) -> (N,)
            label_onehot = npz_data['y_train']
            self.label = np.where(label_onehot > 0)[1]
        elif self.split == 'test':
            data = npz_data['x_test']
            label_onehot = npz_data['y_test']
            self.label = np.where(label_onehot > 0)[1]
        else:
            raise ValueError(f"Invalid split '{self.split}'. Must be 'train' or 'test'.")
        
        # Reshape from (N, T, 150) to (N, T, M, V, C)
        N, T, _ = data.shape
        data = data.reshape((N, T, 2, 25, 3))  # (N, 300, 2, 25, 3)
        
        # Transpose to (N, C, T, V, M) format
        self.data = data.transpose(0, 4, 1, 3, 2)  # (N, 3, 300, 25, 2)
    
    def __len__(self) -> int:
        return len(self.label)
    
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, int]:
        """Get a single sample.
        
        Args:
            index: Sample index.
        
        Returns:
            Tuple of (data, label, index).
        """
        data_numpy = np.array(self.data[index])  # (C, T, V, M)
        label = int(self.label[index])
        
        # Extract primary person (most active)
        data_numpy = self._extract_primary_person(data_numpy)  # (C, T, V, 1)
        
        # Remove padding and crop to valid frames
        data_numpy = self._crop_valid_frames(data_numpy)  # (C, T_valid, V, 1)
        
        # Resize to window_size
        data_numpy = self._resize_temporal(data_numpy, self.window_size)  # (C, window_size, V, 1)
        
        # Apply random rotation augmentation
        if self.random_rot:
            data_numpy = self._random_rotation(data_numpy)
        
        # Convert to tensor
        data_tensor = torch.from_numpy(data_numpy).float()
        
        return data_tensor, label, index
    
    def _extract_primary_person(self, data: np.ndarray) -> np.ndarray:
        """Extract the most active person from the sequence.
        
        Args:
            data: Input data of shape (C, T, V, M).
        
        Returns:
            Data with primary person of shape (C, T, V, 1).
        """
        C, T, V, M = data.shape
        
        if M == 1:
            return data
        
        # Calculate activity per person (sum of absolute values)
        person_activity = np.abs(data).sum(axis=(0, 1, 2))  # (M,)
        primary_person = person_activity.argmax()
        
        return data[:, :, :, primary_person:primary_person+1]
    
    def _crop_valid_frames(self, data: np.ndarray) -> np.ndarray:
        """Remove zero-padded frames and optionally crop.
        
        Args:
            data: Input data of shape (C, T, V, M).
        
        Returns:
            Cropped data of shape (C, T_valid, V, M).
        """
        C, T, V, M = data.shape
        
        # Find valid frames (non-zero)
        frame_activity = np.abs(data).sum(axis=(0, 2, 3))  # (T,)
        valid_frames = frame_activity > 0.001
        
        if not valid_frames.any():
            # If no valid frames, return minimal data
            return data[:, :1, :, :]
        
        # Find first and last valid frame
        valid_indices = np.where(valid_frames)[0]
        first_valid = valid_indices[0]
        last_valid = valid_indices[-1] + 1
        
        # Crop to valid region
        data = data[:, first_valid:last_valid, :, :]
        valid_size = last_valid - first_valid
        
        # Apply temporal cropping with p_interval
        if len(self.p_interval) == 1:
            p = self.p_interval[0]
            bias = int((1 - p) * valid_size / 2)
            data = data[:, bias:valid_size-bias, :, :]
        else:
            # Random crop
            p = np.random.rand() * (self.p_interval[1] - self.p_interval[0]) + self.p_interval[0]
            cropped_length = max(int(np.floor(valid_size * p)), 32)  # Minimum 32 frames
            cropped_length = min(cropped_length, valid_size)
            bias = np.random.randint(0, valid_size - cropped_length + 1)
            data = data[:, bias:bias+cropped_length, :, :]
        
        return data
    
    def _resize_temporal(self, data: np.ndarray, target_length: int) -> np.ndarray:
        """Resize temporal dimension to target length using interpolation.
        
        Args:
            data: Input data of shape (C, T, V, M).
            target_length: Target temporal length.
        
        Returns:
            Resized data of shape (C, target_length, V, M).
        """
        C, T, V, M = data.shape
        
        if T == target_length:
            return data
        
        # Convert to torch tensor for interpolation
        data_torch = torch.from_numpy(data).float()
        
        # Reshape to (C*V*M, T) for interpolation
        data_torch = data_torch.permute(0, 2, 3, 1).contiguous()  # (C, V, M, T)
        data_torch = data_torch.view(C * V * M, T)  # (C*V*M, T)
        
        # Add batch and channel dimensions for F.interpolate
        data_torch = data_torch.unsqueeze(0).unsqueeze(0)  # (1, 1, C*V*M, T)
        
        # Interpolate
        data_torch = torch.nn.functional.interpolate(
            data_torch,
            size=(C * V * M, target_length),
            mode='bilinear',
            align_corners=False
        )
        
        # Reshape back to (C, target_length, V, M)
        data_torch = data_torch.squeeze(0).squeeze(0)  # (C*V*M, target_length)
        data_torch = data_torch.view(C, V, M, target_length)  # (C, V, M, target_length)
        data_torch = data_torch.permute(0, 3, 1, 2).contiguous()  # (C, target_length, V, M)
        
        return data_torch.numpy()
    
    def _random_rotation(self, data: np.ndarray, theta: float = 0.3) -> np.ndarray:
        """Apply random rotation around xyz axes.
        
        Args:
            data: Input data of shape (C, T, V, M).
            theta: Maximum rotation angle in radians (default: 0.3).
        
        Returns:
            Rotated data of shape (C, T, V, M).
        """
        data_torch = torch.from_numpy(data).float()
        C, T, V, M = data_torch.shape
        
        # Reshape to (T, C, V*M)
        data_torch = data_torch.permute(1, 0, 2, 3).contiguous()  # (T, C, V, M)
        data_torch = data_torch.view(T, C, V * M)  # (T, C, V*M)
        
        # Generate random rotation angles
        rot = torch.zeros(3).uniform_(-theta, theta)
        rot = rot.unsqueeze(0).repeat(T, 1)  # (T, 3)
        
        # Compute rotation matrix
        rot_matrix = self._rotation_matrix(rot)  # (T, 3, 3)
        
        # Apply rotation
        data_torch = torch.matmul(rot_matrix, data_torch)  # (T, 3, V*M)
        
        # Reshape back to (C, T, V, M)
        data_torch = data_torch.view(T, C, V, M)
        data_torch = data_torch.permute(1, 0, 2, 3).contiguous()
        
        return data_torch.numpy()
    
    def _rotation_matrix(self, rot: torch.Tensor) -> torch.Tensor:
        """Compute 3D rotation matrix from Euler angles.
        
        Args:
            rot: Rotation angles of shape (T, 3) in radians.
        
        Returns:
            Rotation matrices of shape (T, 3, 3).
        """
        cos_r = rot.cos()
        sin_r = rot.sin()
        T = rot.shape[0]
        
        zeros = torch.zeros(T, 1)
        ones = torch.ones(T, 1)
        
        # Rotation around x-axis
        r1 = torch.stack([ones, zeros, zeros], dim=-1)  # (T, 1, 3)
        rx2 = torch.stack([zeros, cos_r[:, 0:1], sin_r[:, 0:1]], dim=-1)
        rx3 = torch.stack([zeros, -sin_r[:, 0:1], cos_r[:, 0:1]], dim=-1)
        rx = torch.cat([r1, rx2, rx3], dim=1)  # (T, 3, 3)
        
        # Rotation around y-axis
        ry1 = torch.stack([cos_r[:, 1:2], zeros, -sin_r[:, 1:2]], dim=-1)
        r2 = torch.stack([zeros, ones, zeros], dim=-1)
        ry3 = torch.stack([sin_r[:, 1:2], zeros, cos_r[:, 1:2]], dim=-1)
        ry = torch.cat([ry1, r2, ry3], dim=1)  # (T, 3, 3)
        
        # Rotation around z-axis
        rz1 = torch.stack([cos_r[:, 2:3], sin_r[:, 2:3], zeros], dim=-1)
        r3 = torch.stack([zeros, zeros, ones], dim=-1)
        rz2 = torch.stack([-sin_r[:, 2:3], cos_r[:, 2:3], zeros], dim=-1)
        rz = torch.cat([rz1, rz2, r3], dim=1)  # (T, 3, 3)
        
        # Combine rotations: Rz * Ry * Rx
        rot_matrix = torch.matmul(rz, torch.matmul(ry, rx))
        
        return rot_matrix


def collate_fn(batch: List[Tuple]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate function for batching with variable-length sequences.
    
    Args:
        batch: List of (data, label, index) tuples.
    
    Returns:
        Tuple of (data_batch, label_batch, index_batch).
    """
    data_batch = []
    label_batch = []
    index_batch = []
    
    for data, label, index in batch:
        data_batch.append(data)
        label_batch.append(label)
        index_batch.append(index)
    
    # Stack tensors
    data_batch = torch.stack(data_batch, dim=0)
    label_batch = torch.tensor(label_batch, dtype=torch.long)
    index_batch = torch.tensor(index_batch, dtype=torch.long)
    
    return data_batch, label_batch, index_batch
