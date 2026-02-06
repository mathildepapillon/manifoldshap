"""GGMotion Input Wrapper for Exact SHAP Correspondence.

This module wraps GGMotion's datasets to extract INPUT sequences only,
ensuring Lie VAE is trained on EXACTLY the same data that GGMotion processes.

For SHAP analysis: wrapper[i] == ggmotion[i].input_seq (guaranteed)
"""

import sys
from pathlib import Path
from typing import Dict, Any, List
import torch
import numpy as np
from torch.utils.data import Dataset

# Add GGMotion to path
GGMOTION_PATH = Path(__file__).parent.parent.parent.parent / 'GGMotion'
if GGMOTION_PATH.exists():
    sys.path.insert(0, str(GGMOTION_PATH))
else:
    print(f"Warning: GGMotion not found at {GGMOTION_PATH}")

try:
    from utils.data_loader import H36motion3D, Pose3dPW3D, CMU_Motion3D
    GGMOTION_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import GGMotion datasets: {e}")
    print("Make sure GGMotion is available at /home/papillon/code/GGMotion")
    GGMOTION_AVAILABLE = False


class GGMotionInputWrapper(Dataset):
    """Extract INPUT sequences from GGMotion datasets for Lie VAE training.
    
    This wrapper guarantees exact correspondence with GGMotion's preprocessing:
    - wrapper[i]['x'] contains the EXACT same data as ggmotion[i][0] (input_seq)
    - Index is preserved via sample['idx'] for SHAP analysis
    - Optionally normalizes data to match NTU training scale
    
    Args:
        ggmotion_dataset: Instance of H36motion3D, Pose3dPW3D, or CMU_Motion3D
        dataset_type: 'h36m', '3dpw', or 'cmu'
        normalize: Whether to normalize data (subtract mean, divide by std) for better training
    
    Returns:
        Dict with:
            x: (10, D) input sequence - optionally normalized
            y: dummy label (0)
            y_onehot: (num_classes,) one-hot vector
            idx: original GGMotion index (for SHAP correspondence)
    
    Example:
        >>> # Create GGMotion dataset
        >>> gg_dataset = H36motion3D('data/h36m', split=0, ...)
        >>> # Wrap for Lie VAE with normalization
        >>> wrapper = GGMotionInputWrapper(gg_dataset, 'h36m', normalize=True)
        >>> # Get sample
        >>> sample = wrapper[12345]  # Normalized version of gg_dataset[12345][0]
    """
    
    def __init__(self, ggmotion_dataset, dataset_type: str, normalize: bool = True):
        if not GGMOTION_AVAILABLE:
            raise ImportError(
                "GGMotion datasets not available. "
                "Make sure GGMotion is installed at /home/papillon/code/GGMotion"
            )
        
        self.ggmotion_dataset = ggmotion_dataset
        self.dataset_type = dataset_type
        self.normalize = normalize
        
        # Get dataset-specific information
        if dataset_type == 'h36m':
            self.num_classes = 15  # 15 H36M actions
            self.dim = 66  # 22 joints × 3
            self.num_joints = 22
        elif dataset_type == '3dpw':
            self.num_classes = 1  # No action classes
            self.dim = 69  # 23 joints × 3
            self.num_joints = 23
        elif dataset_type == 'cmu':
            self.num_classes = 8  # 8 CMU actions
            self.dim = 75  # 25 joints × 3
            self.num_joints = 25
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
        
        # Compute normalization statistics if requested
        if self.normalize:
            print(f"Computing normalization statistics for {dataset_type}...")
            self._compute_normalization_stats()
        
        print(f"Created GGMotion wrapper for {dataset_type}")
        print(f"  Samples: {len(ggmotion_dataset)}")
        print(f"  Input shape per sample: (10, {self.dim})")
        if self.normalize:
            print(f"  Normalization: mean={self.mean:.4f}, std={self.std:.4f}")
        print(f"  EXACT correspondence: wrapper[i] == ggmotion[i].input_seq" + (" (before norm)" if self.normalize else ""))
    
    def _compute_normalization_stats(self):
        """Compute mean and std over first 1000 samples for normalization."""
        print("  Sampling data for normalization stats...")
        samples = []
        num_samples = min(1000, len(self.ggmotion_dataset))
        
        for i in range(0, num_samples, max(1, num_samples // 100)):  # Sample 100 sequences
            input_seq, _, _ = self.ggmotion_dataset[i]
            input_flat = input_seq.transpose(2, 0, 1).reshape(10, self.dim)
            samples.append(input_flat)
        
        all_data = np.concatenate(samples, axis=0)  # (N, D)
        self.mean = float(all_data.mean())
        self.std = float(all_data.std())
        
        print(f"  Statistics computed: mean={self.mean:.4f}, std={self.std:.4f}")
    
    def __len__(self):
        return len(self.ggmotion_dataset)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get input sequence that EXACTLY matches ggmotion_dataset[idx].
        
        Args:
            idx: Sample index.
        
        Returns:
            Dictionary with x, y, y_onehot, idx.
        """
        # Get from GGMotion dataset
        # Returns: (input_seq, output_seq, all_seqs)
        # input_seq shape: (N_joints, 3, 10)
        input_seq, output_seq, all_seqs = self.ggmotion_dataset[idx]
        
        # Reshape from (N, 3, 10) to (10, N*3) for Lie VAE
        # GGMotion format: (joints, xyz, time)
        # Lie VAE format: (time, joints*xyz)
        input_flat = input_seq.transpose(2, 0, 1).reshape(10, self.dim)
        
        # Normalize if requested (improves training, matches NTU scale)
        if self.normalize:
            input_flat = (input_flat - self.mean) / self.std
        
        # Convert to tensor
        x = torch.from_numpy(input_flat).float()
        
        # Create dummy labels (3DPW doesn't have action labels)
        y_onehot = torch.zeros(self.num_classes).float()
        y_onehot[0] = 1.0
        
        return {
            'x': x,            # (10, D) - optionally normalized
            'y': 0,            # Dummy label
            'y_onehot': y_onehot,
            'idx': idx,        # Critical: maps back to GGMotion index
        }


def ggmotion_input_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Collate function for GGMotion input wrapper.
    
    Args:
        batch: List of samples from GGMotionInputWrapper.
    
    Returns:
        Dictionary with batched tensors.
    """
    return {
        'x': torch.stack([b['x'] for b in batch]),          # (B, 10, D)
        'y': torch.tensor([b['y'] for b in batch]),          # (B,)
        'y_onehot': torch.stack([b['y_onehot'] for b in batch]),  # (B, num_classes)
        'idx': torch.tensor([b['idx'] for b in batch]),      # (B,)
    }


# ============================================================================
# Factory Functions for Easy Dataset Creation
# ============================================================================

def create_h36m_lie_dataset(
    data_path: str,
    split: str = 'train',
    input_n: int = 10,
    output_n: int = 10,
    scale: int = 100,
    sample_rate: int = 2,
    aug: bool = True,
    normalize: bool = True,
    **kwargs
):
    """Create H36M Lie VAE dataset using GGMotion's preprocessing.
    
    This ensures EXACT correspondence with GGMotion's data for SHAP analysis.
    Data is normalized (mean=0, std=1) by default for better training.
    
    Args:
        data_path: Path to H36M data directory.
        split: 'train', 'test', or 'val'.
        input_n: Number of input frames (default: 10).
        output_n: Number of output frames (default: 10).
        scale: Scale factor for GGMotion (default: 100).
        sample_rate: Downsample rate (default: 2 for 50Hz→25Hz).
        aug: Enable augmentation (default: True).
        normalize: Normalize data to mean=0, std=1 (default: True, recommended).
    
    Returns:
        GGMotionInputWrapper instance.
    
    Example:
        >>> dataset = create_h36m_lie_dataset('data/h36m', split='train')
        >>> print(len(dataset))  # ~222,000 samples
        >>> sample = dataset[0]  # (10, 66) normalized input sequence
    """
    if not GGMOTION_AVAILABLE:
        raise ImportError("GGMotion not available")
    
    # Map split names
    split_map = {'train': 0, 'test': 1, 'val': 2}
    split_id = split_map.get(split, 0)
    
    print(f"Creating H36M GGMotion dataset (split={split})...")
    
    # Create GGMotion dataset with exact parameters
    ggmotion_ds = H36motion3D(
        path_to_data=data_path,
        actions='all',
        input_n=input_n,
        output_n=output_n,
        split=split_id,
        scale=scale,
        sample_rate=sample_rate,
        aug=aug,
        hop=-1,
    )
    
    print(f"GGMotion H36M dataset created: {len(ggmotion_ds)} samples")
    
    # Wrap for Lie VAE with normalization
    return GGMotionInputWrapper(ggmotion_ds, 'h36m', normalize=normalize)


def create_3dpw_lie_dataset(
    data_path: str,
    split: str = 'train',
    input_n: int = 10,
    output_n: int = 12,
    scale: int = 100,
    aug: bool = True,
    normalize: bool = True,
    **kwargs
):
    """Create 3DPW Lie VAE dataset using GGMotion's preprocessing.
    
    Data is normalized (mean=0, std=1) by default for better training.
    
    Args:
        data_path: Path to 3DPW data directory.
        split: 'train', 'test', or 'validation'.
        input_n: Number of input frames (default: 10).
        output_n: Number of output frames (default: 12 for 3DPW).
        scale: Scale factor for GGMotion (default: 100).
        aug: Enable augmentation (default: True).
        normalize: Normalize data to mean=0, std=1 (default: True, recommended).
    
    Returns:
        GGMotionInputWrapper instance.
    """
    if not GGMOTION_AVAILABLE:
        raise ImportError("GGMotion not available")
    
    split_map = {'train': 0, 'test': 1, 'validation': 2}
    split_id = split_map.get(split, 0)
    
    print(f"Creating 3DPW GGMotion dataset (split={split})...")
    
    ggmotion_ds = Pose3dPW3D(
        path_to_data=data_path,
        actions='all',
        input_n=input_n,
        output_n=output_n,
        split=split_id,
        scale=scale,
        aug=aug,
        hop=-1,
    )
    
    print(f"GGMotion 3DPW dataset created: {len(ggmotion_ds)} samples")
    
    return GGMotionInputWrapper(ggmotion_ds, '3dpw', normalize=normalize)


def create_cmu_lie_dataset(
    data_path: str,
    split: str = 'train',
    input_n: int = 10,
    output_n: int = 10,
    scale: int = 100,
    sample_rate: int = 2,
    aug: bool = True,
    normalize: bool = True,
    **kwargs
):
    """Create CMU Lie VAE dataset using GGMotion's preprocessing.
    
    Data is normalized (mean=0, std=1) by default for better training.
    
    Args:
        data_path: Path to CMU data directory.
        split: 'train' or 'test'.
        input_n: Number of input frames (default: 10).
        output_n: Number of output frames (default: 10).
        scale: Scale factor for GGMotion (default: 100).
        sample_rate: Downsample rate (default: 2).
        aug: Enable augmentation (default: True).
        normalize: Normalize data to mean=0, std=1 (default: True, recommended).
    
    Returns:
        GGMotionInputWrapper instance.
    """
    if not GGMOTION_AVAILABLE:
        raise ImportError("GGMotion not available")
    
    split_id = 0 if split == 'train' else 1
    
    print(f"Creating CMU GGMotion dataset (split={split})...")
    
    ggmotion_ds = CMU_Motion3D(
        path_to_data=data_path,
        actions='all',
        input_n=input_n,
        output_n=output_n,
        split=split_id,
        scale=scale,
        sample_rate=sample_rate,
        aug=aug,
        hop=-1,
    )
    
    print(f"GGMotion CMU dataset created: {len(ggmotion_ds)} samples")
    
    return GGMotionInputWrapper(ggmotion_ds, 'cmu', normalize=normalize)
