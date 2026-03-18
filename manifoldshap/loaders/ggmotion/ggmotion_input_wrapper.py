"""GGMotion Input Wrapper for Exact SHAP Correspondence.

This module wraps GGMotion's datasets to extract INPUT sequences only,
ensuring Lie VAE is trained on EXACTLY the same data that GGMotion processes.

For SHAP analysis: wrapper[i] == ggmotion[i].input_seq (guaranteed)
"""

import hashlib
import sys
from pathlib import Path
from typing import Dict, Any, List
import torch
import numpy as np
from torch.utils.data import Dataset
import time

# Add GGMotion to path
GGMOTION_PATH = Path(__file__).parent.parent.parent.parent / 'GGMotion'
GGMOTION_PATH_ABS = GGMOTION_PATH.resolve()  # Convert to absolute path

# Also try common alternative location
GGMOTION_ALT = Path('/home/papillon/code/GGMotion')

if GGMOTION_PATH_ABS.exists():
    sys.path.insert(0, str(GGMOTION_PATH_ABS))
elif GGMOTION_ALT.exists():
    sys.path.insert(0, str(GGMOTION_ALT))
    print(f"Using GGMotion from: {GGMOTION_ALT}")
else:
    print(f"Warning: GGMotion not found at {GGMOTION_PATH_ABS} or {GGMOTION_ALT}")

try:
    from utils.data_loader import H36motion3D, Pose3dPW3D, CMU_Motion3D
    GGMOTION_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import GGMotion datasets: {e}")
    print("Make sure GGMotion is available at /home/papillon/code/GGMotion")
    GGMOTION_AVAILABLE = False


def _compute_cmu_action_labels(ggmotion_dataset) -> np.ndarray:
    """Reconstruct per-sample 0-indexed action labels for CMU_Motion3D.

    CMU_Motion3D does not store action_labels (unlike H36motion3D). This helper
    replicates the sliding-window counting logic inside load_data_cmu_3d so that
    the resulting label array is aligned 1-to-1 with ggmotion_dataset.used_seqs.

    The CMU data directory has one subdirectory per action, each containing
    numbered .txt subaction files:
        {path_to_data}/{action}/{action}_{subaction_idx}.txt

    For the train split: n_samples = num_frames - seq_len + 1  (sliding windows)
    For the test  split: n_samples = number of test windows determined by test_manner

    Args:
        ggmotion_dataset: An instance of CMU_Motion3D.

    Returns:
        np.ndarray of shape (S,) with dtype int64, where S == len(ggmotion_dataset).
    """
    import os

    # CMU_Motion3D canonical action list (order matches load_data_cmu_3d iteration)
    CMU_ACTIONS = [
        "basketball", "basketball_signal", "directing_traffic",
        "jumping", "running", "soccer", "walking", "washwindow",
    ]

    path_to_data = ggmotion_dataset.path_to_data
    split = ggmotion_dataset.split          # 0 = train, else test
    input_n = ggmotion_dataset.input_n
    output_n = ggmotion_dataset.output_n
    seq_len = input_n + output_n

    split_dir = os.path.join(path_to_data, 'train' if split == 0 else 'test')

    action_labels = []
    for action_idx, action in enumerate(CMU_ACTIONS):
        action_dir = os.path.join(split_dir, action)
        if not os.path.isdir(action_dir):
            continue

        txt_files = [f for f in os.listdir(action_dir) if f.endswith('.txt')]
        n_subactions = len(txt_files)

        for sub_acts in range(1, n_subactions + 1):
            filename = os.path.join(action_dir, f'{action}_{sub_acts}.txt')
            if not os.path.isfile(filename):
                continue
            # Count raw frames — load only the line count, not the data
            with open(filename, 'r') as fh:
                n_raw_frames = sum(1 for _ in fh)
            # Mirror load_data_cmu_3d: downsample by sample_rate (default 2)
            sample_rate = getattr(ggmotion_dataset, 'sample_rate', 2)
            num_frames = len(range(0, n_raw_frames, sample_rate))
            if num_frames < seq_len:
                continue
            n_samples = num_frames - seq_len + 1
            action_labels.extend([action_idx] * n_samples)

    labels = np.array(action_labels, dtype=np.int64)
    unique, counts = np.unique(labels, return_counts=True)
    print(f"CMU action labels reconstructed: {len(labels)} samples total")
    for idx, cnt in zip(unique, counts):
        print(f"  action {idx} ({CMU_ACTIONS[idx]}): {cnt} samples")
    return labels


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
        precomputed_mean: Optional precomputed mean for normalization (e.g., from training set)
        precomputed_std: Optional precomputed std for normalization (e.g., from training set)
    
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
    
    def __init__(self, ggmotion_dataset, dataset_type: str, normalize: bool = True, 
                 precomputed_mean: float = None, precomputed_std: float = None):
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
        
        # Inject CMU action labels — CMU_Motion3D does not store action_labels,
        # so we reconstruct them by replicating load_data_cmu_3d's file-counting logic.
        if dataset_type == 'cmu' and not hasattr(ggmotion_dataset, 'action_labels'):
            action_labels = _compute_cmu_action_labels(ggmotion_dataset)
            ggmotion_dataset.action_labels = action_labels

        # Handle normalization statistics
        if self.normalize:
            if precomputed_mean is not None and precomputed_std is not None:
                # Use precomputed statistics (e.g., from training set)
                self.mean = precomputed_mean
                self.std = precomputed_std
                print(f"Using precomputed normalization statistics for {dataset_type}")
                print(f"  mean={self.mean:.4f}, std={self.std:.4f}")
            else:
                # Compute statistics from this dataset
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
        # #region agent log
        import json
        with open('/home/papillon/code/manifoldshap/.cursor/debug.log', 'a') as f:
            f.write(json.dumps({"location":"ggmotion_input_wrapper.py:109","message":"Starting normalization stats computation","data":{"dataset_type":self.dataset_type,"dataset_len":len(self.ggmotion_dataset)},"timestamp":int(time.time()*1000),"sessionId":"debug-session","runId":"norm-check","hypothesisId":"H1"}) + "\n")
        # #endregion
        
        print("  Sampling data for normalization stats...")
        samples = []
        num_samples = min(1000, len(self.ggmotion_dataset))
        
        # #region agent log
        with open('/home/papillon/code/manifoldshap/.cursor/debug.log', 'a') as f:
            f.write(json.dumps({"location":"ggmotion_input_wrapper.py:117","message":"Sampling sequences for stats","data":{"num_samples":num_samples,"sample_stride":max(1,num_samples//100)},"timestamp":int(time.time()*1000),"sessionId":"debug-session","runId":"norm-check","hypothesisId":"H1"}) + "\n")
        # #endregion
        
        for i in range(0, num_samples, max(1, num_samples // 100)):  # Sample 100 sequences
            input_seq, _, _ = self.ggmotion_dataset[i]
            input_flat = input_seq.transpose(2, 0, 1).reshape(10, self.dim)
            samples.append(input_flat)
        
        all_data = np.concatenate(samples, axis=0)  # (N, D)
        self.mean = float(all_data.mean())
        self.std = float(all_data.std())
        
        # #region agent log
        with open('/home/papillon/code/manifoldshap/.cursor/debug.log', 'a') as f:
            f.write(json.dumps({"location":"ggmotion_input_wrapper.py:133","message":"Normalization stats computed","data":{"mean":self.mean,"std":self.std,"data_min":float(all_data.min()),"data_max":float(all_data.max()),"data_shape":list(all_data.shape)},"timestamp":int(time.time()*1000),"sessionId":"debug-session","runId":"norm-check","hypothesisId":"H1"}) + "\n")
        # #endregion
        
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
        
        # #region agent log
        if idx < 5:  # Only log first 5 samples to avoid spam
            import json
            with open('/home/papillon/code/manifoldshap/.cursor/debug.log', 'a') as f:
                f.write(json.dumps({"location":"ggmotion_input_wrapper.py:154","message":"Data before normalization","data":{"idx":idx,"normalize":self.normalize,"raw_mean":float(input_flat.mean()),"raw_std":float(input_flat.std()),"raw_min":float(input_flat.min()),"raw_max":float(input_flat.max())},"timestamp":int(time.time()*1000),"sessionId":"debug-session","runId":"norm-check","hypothesisId":"H2"}) + "\n")
        # #endregion
        
        # Normalize if requested (improves training, matches NTU scale)
        if self.normalize:
            input_flat = (input_flat - self.mean) / self.std
        
        # #region agent log
        if idx < 5:  # Only log first 5 samples
            import json
            with open('/home/papillon/code/manifoldshap/.cursor/debug.log', 'a') as f:
                f.write(json.dumps({"location":"ggmotion_input_wrapper.py:165","message":"Data after normalization","data":{"idx":idx,"normalized":self.normalize,"final_mean":float(input_flat.mean()),"final_std":float(input_flat.std()),"final_min":float(input_flat.min()),"final_max":float(input_flat.max())},"timestamp":int(time.time()*1000),"sessionId":"debug-session","runId":"norm-check","hypothesisId":"H2"}) + "\n")
        # #endregion
        
        # Convert to tensor
        x = torch.from_numpy(input_flat).float()
        
        # Action label: use real labels for H36M/CMU when available, dummy for 3DPW
        action_labels = getattr(self.ggmotion_dataset, 'action_labels', None)
        if self.dataset_type in ('h36m', 'cmu') and action_labels is not None:
            y = int(action_labels[idx])
            y_onehot = torch.zeros(self.num_classes).float()
            y_onehot[y] = 1.0
        else:
            # 3DPW or datasets without action labels
            y = 0
            y_onehot = torch.zeros(self.num_classes).float()
            y_onehot[0] = 1.0
        
        return {
            'x': x,            # (10, D) - optionally normalized
            'y': y,
            'y_onehot': y_onehot,
            'idx': idx,        # Critical: maps back to GGMotion index
        }


class H36MCachedDataset(Dataset):
    """Dataset that loads H36M data from a precomputed NPZ cache.

    Returns the same sample format as GGMotionInputWrapper (x, y, y_onehot, idx)
    and exposes .mean / .std for validation precomputation. Used when cache exists
    so we skip GGMotion loading entirely.
    """
    CACHE_VERSION = 1
    NUM_CLASSES = 15
    DIM = 66

    def __init__(
        self,
        data: np.ndarray,
        actions: np.ndarray,
        mean: float,
        std: float,
        normalize: bool = True,
        precomputed_mean: float = None,
        precomputed_std: float = None,
    ):
        # data: (N, 10, 66) float32 un-normalized; actions: (N,) int
        self.data = np.asarray(data, dtype=np.float32)
        self.actions = np.asarray(actions, dtype=np.int64)
        self.normalize = normalize
        self.num_classes = self.NUM_CLASSES
        self.dim = self.DIM
        if normalize and precomputed_mean is not None and precomputed_std is not None:
            self.mean = float(precomputed_mean)
            self.std = float(precomputed_std)
        else:
            self.mean = float(mean)
            self.std = float(std)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        x_raw = self.data[idx].copy()
        if self.normalize:
            x_raw = (x_raw - self.mean) / self.std
        x = torch.from_numpy(x_raw).float()
        y = int(self.actions[idx])
        y_onehot = torch.zeros(self.num_classes).float()
        y_onehot[y] = 1.0
        return {
            'x': x,
            'y': y,
            'y_onehot': y_onehot,
            'idx': idx,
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
    precomputed_mean: float = None,
    precomputed_std: float = None,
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
        precomputed_mean: Optional precomputed mean from training set.
        precomputed_std: Optional precomputed std from training set.
    
    Returns:
        GGMotionInputWrapper instance.
    
    Example:
        >>> dataset = create_h36m_lie_dataset('data/h36m', split='train')
        >>> print(len(dataset))  # ~222,000 samples
        >>> sample = dataset[0]  # (10, 66) normalized input sequence
    """
    if not GGMOTION_AVAILABLE:
        raise ImportError("GGMotion not available")

    use_cache = kwargs.pop('use_cache', True)

    # Try load from cache (when use_cache and cache exists and is valid)
    if use_cache:
        try:
            abs_data_path = Path(data_path).resolve()
            key_str = f"{abs_data_path}_{split}_{input_n}_{output_n}_{scale}_{sample_rate}_{aug}"
            key = hashlib.sha256(key_str.encode()).hexdigest()[:16]
            cache_dir = abs_data_path / '.h36m_cache'
            cache_path = cache_dir / f'{key}.npz'
            if cache_path.exists():
                z = np.load(cache_path)
                try:
                    data = np.asarray(z['data'], dtype=np.float32).copy()
                    actions = np.asarray(z['actions'], dtype=np.int64).copy()
                    mean = float(z['mean'])
                    std = float(z['std'])
                    version = int(z.get('version', 0))
                finally:
                    z.close()
                if (version == H36MCachedDataset.CACHE_VERSION
                        and data.ndim == 3
                        and data.shape[1:] == (10, 66)
                        and len(actions) == len(data)):
                    cached = H36MCachedDataset(
                        data=data,
                        actions=actions,
                        mean=mean,
                        std=std,
                        normalize=normalize,
                        precomputed_mean=precomputed_mean,
                        precomputed_std=precomputed_std,
                    )
                    print(f"H36M loaded from cache: {cache_path} ({len(cached)} samples)")
                    return cached
                # else: invalid version or shape, fall through
        except Exception as e:
            print(f"H36M cache load failed, loading from scratch: {e}")
    
    # #region agent log
    import json
    with open('/home/papillon/code/manifoldshap/.cursor/debug.log', 'a') as f:
        f.write(json.dumps({"location":"ggmotion_input_wrapper.py:228","message":"Creating H36M dataset","data":{"split":split,"normalize":normalize,"scale":scale,"sample_rate":sample_rate,"aug":aug,"input_n":input_n,"output_n":output_n},"timestamp":int(time.time()*1000),"sessionId":"debug-session","runId":"norm-check","hypothesisId":"H4"}) + "\n")
    # #endregion
    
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
    wrapper = GGMotionInputWrapper(ggmotion_ds, 'h36m', normalize=normalize,
                                   precomputed_mean=precomputed_mean,
                                   precomputed_std=precomputed_std)

    # Try write cache for next time (when use_cache and we have mean/std)
    if use_cache and normalize and getattr(wrapper, 'mean', None) is not None and getattr(wrapper, 'std', None) is not None:
        try:
            abs_data_path = Path(data_path).resolve()
            key_str = f"{abs_data_path}_{split}_{input_n}_{output_n}_{scale}_{sample_rate}_{aug}"
            key = hashlib.sha256(key_str.encode()).hexdigest()[:16]
            cache_dir = abs_data_path / '.h36m_cache'
            cache_path = cache_dir / f'{key}.npz'
            n = len(wrapper)
            data_list = []
            actions_list = []
            for idx in range(n):
                sample = wrapper[idx]
                x_raw = sample['x'].numpy() * wrapper.std + wrapper.mean
                data_list.append(x_raw)
                actions_list.append(sample['y'])
            np_data = np.stack(data_list, axis=0).astype(np.float32)
            np_actions = np.array(actions_list, dtype=np.int64)
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path,
                data=np_data,
                actions=np_actions,
                mean=np.float64(wrapper.mean),
                std=np.float64(wrapper.std),
                version=H36MCachedDataset.CACHE_VERSION,
            )
            print(f"H36M cache written: {cache_path}")
        except Exception as e:
            print(f"H36M cache write failed: {e}")

    return wrapper


def create_3dpw_lie_dataset(
    data_path: str,
    split: str = 'train',
    input_n: int = 10,
    output_n: int = 12,
    scale: int = 100,
    aug: bool = True,
    normalize: bool = True,
    precomputed_mean: float = None,
    precomputed_std: float = None,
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
        precomputed_mean: Optional precomputed mean from training set.
        precomputed_std: Optional precomputed std from training set.
    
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
    
    return GGMotionInputWrapper(ggmotion_ds, '3dpw', normalize=normalize,
                                 precomputed_mean=precomputed_mean,
                                 precomputed_std=precomputed_std)


def create_cmu_lie_dataset(
    data_path: str,
    split: str = 'train',
    input_n: int = 10,
    output_n: int = 10,
    scale: int = 100,
    sample_rate: int = 2,
    aug: bool = True,
    normalize: bool = True,
    precomputed_mean: float = None,
    precomputed_std: float = None,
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
        precomputed_mean: Optional precomputed mean from training set.
        precomputed_std: Optional precomputed std from training set.
    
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
    
    # Store sample_rate on the dataset so _compute_cmu_action_labels can read it.
    # CMU_Motion3D does not persist this attribute itself.
    ggmotion_ds.sample_rate = sample_rate

    print(f"GGMotion CMU dataset created: {len(ggmotion_ds)} samples")

    return GGMotionInputWrapper(ggmotion_ds, 'cmu', normalize=normalize,
                                 precomputed_mean=precomputed_mean,
                                 precomputed_std=precomputed_std)
