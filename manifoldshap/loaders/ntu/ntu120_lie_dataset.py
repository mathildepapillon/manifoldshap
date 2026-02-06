"""NTU-120 Dataset Loader for Lie VAE.

This module adapts the NTU RGB+D 120 skeleton data (25 joints, 120 actions)
for use with the Lie VAE recurrent architecture.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, List, Optional
import random


class NTU120LieDataset(Dataset):
    """NTU RGB+D 120 25-joint dataset for Lie VAE.
    
    Loads NTU120 skeleton data and formats it for the recurrent
    Lie VAE architecture (flattened joint sequences).
    
    Args:
        data_path: Path to NTU120_CSub.npz or NTU120_CSet.npz file.
        split: 'train' or 'test' split.
        motion_length: Target sequence length (default: 60).
        random_rot: Apply random rotation augmentation (default: True).
        p_interval: Temporal crop ratio interval (default: [0.5, 1.0]).
        debug: Use only first 100 samples (default: False).
        do_offset: Apply root offset normalization (default: True).
    
    Returns:
        Dictionary with keys:
            - x: Motion sequence of shape (T, 75) where 75 = 25 joints × 3
            - y: Action class label (0-119)
            - y_onehot: One-hot encoded label (120,)
            - idx: Sample index
    """
    
    def __init__(
        self,
        data_path: str,
        split: str = 'train',
        motion_length: int = 60,
        random_rot: bool = True,
        p_interval: Optional[List[float]] = None,
        debug: bool = False,
        do_offset: bool = True,
    ):
        super().__init__()
        
        self.data_path = data_path
        self.split = split
        self.motion_length = motion_length
        self.random_rot = random_rot
        self.p_interval = p_interval if p_interval is not None else [0.5, 1.0]
        self.debug = debug
        self.do_offset = do_offset
        self.num_classes = 120  # NTU120 has 120 action classes
        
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
            # Extract labels: (N, 120) -> (N,)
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
        
        print(f"Loaded {N} {self.split} samples from NTU120")
    
    def __len__(self) -> int:
        return len(self.label)
    
    def _extract_primary_person(self, data: np.ndarray) -> np.ndarray:
        """Extract primary person from multi-person data.
        
        Args:
            data: Array of shape (C, T, V, M).
        
        Returns:
            Array of shape (C, T, V) with primary person.
        """
        C, T, V, M = data.shape
        
        # Sum energy over all frames and joints for each person
        energy = np.sum(data ** 2, axis=(0, 1, 2))  # (M,)
        
        # Select person with highest energy
        main_person_idx = np.argmax(energy)
        
        return data[:, :, :, main_person_idx]  # (C, T, V)
    
    def _detect_motion_length(self, data: np.ndarray) -> int:
        """Detect actual motion length by finding last non-zero frame.
        
        NTU sequences are padded with zeros to 300 frames. This method finds
        the last frame with actual motion data to avoid sampling from padding.
        
        Args:
            data: Array of shape (C, T, V).
        
        Returns:
            Index of last frame with non-zero data (1-indexed length).
        """
        C, T, V = data.shape
        
        # Check frame energy from end to start
        for t in range(T - 1, -1, -1):
            frame_energy = np.sum(data[:, t, :] ** 2)
            if frame_energy > 1e-6:  # Small threshold to handle floating point errors
                return t + 1  # Return 1-indexed length
        
        # If all frames are zero, return 1 (at least keep first frame)
        return 1
    
    def _temporal_crop(self, data: np.ndarray) -> np.ndarray:
        """Crop or pad to target motion length.
        
        Detects actual motion length (excluding padding zeros) and samples
        from the valid motion region only.
        
        Args:
            data: Array of shape (C, T, V).
        
        Returns:
            Array of shape (C, motion_length, V).
        """
        C, T, V = data.shape
        
        # Detect actual motion length (exclude padding zeros)
        actual_length = self._detect_motion_length(data)
        
        # Crop to actual motion first
        data = data[:, :actual_length, :]
        T = actual_length
        
        if T < self.motion_length:
            # Pad by repeating last frame
            gap = self.motion_length - T
            last_frame = data[:, -1:, :]  # (C, 1, V)
            padding = np.tile(last_frame, (1, gap, 1))  # (C, gap, V)
            data = np.concatenate([data, padding], axis=1)
        elif T > self.motion_length:
            # For training: random crop from actual motion
            # For validation: resample to ensure consistency
            if self.split == 'train':
                # Random crop from actual motion region
                p = np.random.uniform(*self.p_interval)
                cropped_length = int(np.ceil(self.motion_length * p))
                
                if T - cropped_length > 0:
                    start_idx = random.randint(0, T - cropped_length)
                else:
                    start_idx = 0
                
                data = data[:, start_idx:start_idx + cropped_length, :]
                
                # Resample if needed
                if cropped_length != self.motion_length:
                    data = self._resample(data, self.motion_length)
            else:
                # For validation: always use consistent sampling
                # Resample entire sequence to target length
                data = self._resample(data, self.motion_length)
        
        return data
    
    def _resample(self, data: np.ndarray, target_length: int) -> np.ndarray:
        """Resample sequence to target length.
        
        Args:
            data: Array of shape (C, T, V).
            target_length: Target temporal length.
        
        Returns:
            Array of shape (C, target_length, V).
        """
        C, T, V = data.shape
        
        if T == target_length:
            return data
        
        # Linear interpolation
        indices = np.linspace(0, T - 1, target_length)
        resampled = np.zeros((C, target_length, V))
        
        for c in range(C):
            for v in range(V):
                resampled[c, :, v] = np.interp(indices, np.arange(T), data[c, :, v])
        
        return resampled
    
    def _apply_rotation(self, data: np.ndarray) -> np.ndarray:
        """Apply random rotation around Y axis.
        
        Args:
            data: Array of shape (C, T, V).
        
        Returns:
            Rotated array of shape (C, T, V).
        """
        if not self.random_rot:
            return data
        
        # Random rotation angle
        theta = np.random.uniform(-np.pi / 18, np.pi / 18)  # ±10 degrees
        
        # Rotation matrix around Y axis
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        
        # Apply rotation to x and z coordinates
        x = data[0, :, :]  # (T, V)
        z = data[2, :, :]  # (T, V)
        
        x_rot = cos_theta * x - sin_theta * z
        z_rot = sin_theta * x + cos_theta * z
        
        data_rot = data.copy()
        data_rot[0, :, :] = x_rot
        data_rot[2, :, :] = z_rot
        
        return data_rot
    
    def _apply_offset(self, data: np.ndarray) -> np.ndarray:
        """Apply root offset normalization.
        
        Centers the skeleton at origin using first frame's root joint (joint 0).
        
        Args:
            data: Array of shape (C, T, V).
        
        Returns:
            Offset-normalized array of shape (C, T, V).
        """
        if not self.do_offset:
            return data
        
        # Root joint is joint 0 (spine base)
        root_offset = data[:, 0:1, 0:1]  # (C, 1, 1) - first frame, root joint
        
        # Subtract offset from all joints
        data = data - root_offset
        
        return data
    
    def __getitem__(self, index: int) -> dict:
        """Get a single sample.
        
        Args:
            index: Sample index.
        
        Returns:
            Dictionary with motion, label, one-hot label, and index.
        """
        data_numpy = np.array(self.data[index])  # (C, T, V, M) = (3, 300, 25, 2)
        label = int(self.label[index])
        
        # Extract primary person
        data_numpy = self._extract_primary_person(data_numpy)  # (C, T, V) = (3, 300, 25)
        
        # Temporal crop/pad
        data_numpy = self._temporal_crop(data_numpy)  # (C, motion_length, V)
        
        # Apply rotation augmentation
        if self.split == 'train':
            data_numpy = self._apply_rotation(data_numpy)
        
        # Apply root offset
        data_numpy = self._apply_offset(data_numpy)
        
        # Reshape to (T, V, C)
        data_numpy = data_numpy.transpose(1, 2, 0)  # (T, V, C) = (60, 25, 3)
        
        # Flatten to (T, 75) where 75 = 25 joints × 3
        motion = data_numpy.reshape(self.motion_length, -1)  # (T, 75)
        
        # Create one-hot label for 120 classes
        y_onehot = np.zeros(self.num_classes)
        y_onehot[label] = 1.0
        
        return {
            'x': torch.from_numpy(motion).float(),
            'y': label,
            'y_onehot': torch.from_numpy(y_onehot).float(),
            'idx': index,
        }


def ntu120_lie_collate_fn(batch: List[dict]) -> dict:
    """Collate function for batching NTU-120 sequences.
    
    Args:
        batch: List of sample dictionaries.
    
    Returns:
        Batched dictionary with stacked tensors.
    """
    x = torch.stack([item['x'] for item in batch], dim=0)  # (B, T, 75)
    y = torch.tensor([item['y'] for item in batch], dtype=torch.long)  # (B,)
    y_onehot = torch.stack([item['y_onehot'] for item in batch], dim=0)  # (B, 120)
    idx = torch.tensor([item['idx'] for item in batch], dtype=torch.long)  # (B,)
    
    return {
        'x': x,
        'y': y,
        'y_onehot': y_onehot,
        'idx': idx,
    }
