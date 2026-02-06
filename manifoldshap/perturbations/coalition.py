"""Coalition mask utilities for Shapley value computation.

This module provides utilities for creating masks that define coalitions
(subsets of features) for on-manifold Shapley value computation.

Masks are boolean tensors where:
    - True = feature is IN the coalition (kept)
    - False = feature is OUT of the coalition (masked with -1)
"""

from typing import List, Optional, Set, Tuple, Union

import torch
import numpy as np

from .body_parts import get_body_part_joints, ALL_JOINTS


def create_coalition_mask(
    batch_size: int,
    temporal_frames: int,
    num_joints: int,
    num_persons: int,
    joints_to_keep: Optional[List[int]] = None,
    frames_to_keep: Optional[List[int]] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Create a coalition mask for skeleton sequences.
    
    Args:
        batch_size: Batch size.
        temporal_frames: Number of temporal frames.
        num_joints: Number of joints.
        num_persons: Number of persons.
        joints_to_keep: List of joint indices to keep. If None, keep all.
        frames_to_keep: List of frame indices to keep. If None, keep all.
        device: Device for the mask tensor.
    
    Returns:
        Boolean mask of shape (B, T, V, M).
    
    Example:
        >>> mask = create_coalition_mask(4, 64, 25, 2, joints_to_keep=[0, 1, 2])
        >>> mask.shape
        torch.Size([4, 64, 25, 2])
    """
    mask = torch.ones(batch_size, temporal_frames, num_joints, num_persons, 
                      dtype=torch.bool, device=device)
    
    if joints_to_keep is not None:
        # Mask out joints not in the list
        joints_set = set(joints_to_keep)
        for j in range(num_joints):
            if j not in joints_set:
                mask[:, :, j, :] = False
    
    if frames_to_keep is not None:
        # Mask out frames not in the list
        frames_set = set(frames_to_keep)
        for t in range(temporal_frames):
            if t not in frames_set:
                mask[:, t, :, :] = False
    
    return mask


def apply_mask(
    x: torch.Tensor,
    mask: torch.Tensor,
    mask_value: float = -1.0,
) -> torch.Tensor:
    """Apply a coalition mask to skeleton data.
    
    Masked positions (where mask is False) are replaced with mask_value.
    
    Args:
        x: Input tensor of shape (B, C, T, V, M).
        mask: Boolean mask of shape (B, T, V, M).
        mask_value: Value to use for masked positions. Default: -1.0.
    
    Returns:
        Masked tensor of shape (B, C, T, V, M).
    """
    # Expand mask to match x dimensions
    mask_expanded = mask.unsqueeze(1).expand_as(x)
    
    x_masked = x.clone()
    x_masked[~mask_expanded] = mask_value
    
    return x_masked


def spatial_mask(
    batch_size: int,
    temporal_frames: int,
    num_joints: int,
    num_persons: int,
    body_parts: List[str],
    keep: bool = True,
    dataset: str = 'ntu',
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Create a spatial (body part) coalition mask.
    
    Args:
        batch_size: Batch size.
        temporal_frames: Number of temporal frames.
        num_joints: Number of joints.
        num_persons: Number of persons.
        body_parts: List of body part names to include/exclude.
        keep: If True, keep specified parts. If False, mask them out.
        dataset: Dataset type ('ntu', 'h36m', '3dpw', 'cmu'). Default: 'ntu'.
        device: Device for the mask tensor.
    
    Returns:
        Boolean mask of shape (B, T, V, M).
    
    Example:
        >>> mask = spatial_mask(4, 64, 25, 2, ['left_arm'], keep=True)
        >>> mask.sum()  # Only left arm joints are True
    """
    # Get joints for specified body parts
    joints = []
    for part in body_parts:
        joints.extend(get_body_part_joints(part, dataset=dataset))
    joints = list(set(joints))  # Remove duplicates
    
    if keep:
        joints_to_keep = joints
    else:
        # Keep everything except specified joints
        joints_to_keep = [j for j in range(num_joints) if j not in joints]
    
    return create_coalition_mask(
        batch_size, temporal_frames, num_joints, num_persons,
        joints_to_keep=joints_to_keep,
        device=device,
    )


def temporal_mask(
    batch_size: int,
    temporal_frames: int,
    num_joints: int,
    num_persons: int,
    strategy: str = "first_half",
    keep_ratio: float = 0.5,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Create a temporal coalition mask.
    
    Args:
        batch_size: Batch size.
        temporal_frames: Number of temporal frames.
        num_joints: Number of joints.
        num_persons: Number of persons.
        strategy: Temporal masking strategy:
            - 'first_half': Keep first half of frames
            - 'last_half': Keep last half of frames
            - 'middle': Keep middle frames
            - 'random': Keep random frames
            - 'first_n': Keep first n frames (n = keep_ratio * total)
            - 'last_n': Keep last n frames
        keep_ratio: Ratio of frames to keep (for random/n strategies).
        device: Device for the mask tensor.
    
    Returns:
        Boolean mask of shape (B, T, V, M).
    
    Example:
        >>> mask = temporal_mask(4, 64, 25, 2, strategy='first_half')
        >>> mask[:, :32, :, :].all()  # First half is all True
        True
    """
    n_keep = int(temporal_frames * keep_ratio)
    
    if strategy == "first_half":
        frames_to_keep = list(range(temporal_frames // 2))
    elif strategy == "last_half":
        frames_to_keep = list(range(temporal_frames // 2, temporal_frames))
    elif strategy == "middle":
        start = (temporal_frames - n_keep) // 2
        frames_to_keep = list(range(start, start + n_keep))
    elif strategy == "random":
        frames_to_keep = sorted(np.random.choice(
            temporal_frames, size=n_keep, replace=False
        ).tolist())
    elif strategy == "first_n":
        frames_to_keep = list(range(n_keep))
    elif strategy == "last_n":
        frames_to_keep = list(range(temporal_frames - n_keep, temporal_frames))
    else:
        raise ValueError(f"Unknown temporal strategy: {strategy}")
    
    return create_coalition_mask(
        batch_size, temporal_frames, num_joints, num_persons,
        frames_to_keep=frames_to_keep,
        device=device,
    )


def combined_mask(
    batch_size: int,
    temporal_frames: int,
    num_joints: int,
    num_persons: int,
    body_parts: Optional[List[str]] = None,
    frames_to_keep: Optional[List[int]] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Create a combined spatial-temporal coalition mask.
    
    Args:
        batch_size: Batch size.
        temporal_frames: Number of temporal frames.
        num_joints: Number of joints.
        num_persons: Number of persons.
        body_parts: List of body part names to keep.
        frames_to_keep: List of frame indices to keep.
        device: Device for the mask tensor.
    
    Returns:
        Boolean mask of shape (B, T, V, M).
    """
    joints_to_keep = None
    if body_parts is not None:
        joints_to_keep = []
        for part in body_parts:
            joints_to_keep.extend(get_body_part_joints(part))
        joints_to_keep = list(set(joints_to_keep))
    
    return create_coalition_mask(
        batch_size, temporal_frames, num_joints, num_persons,
        joints_to_keep=joints_to_keep,
        frames_to_keep=frames_to_keep,
        device=device,
    )


def generate_all_coalitions(
    feature_names: List[str],
) -> List[Set[str]]:
    """Generate all possible coalitions (power set) of features.
    
    Args:
        feature_names: List of feature names.
    
    Returns:
        List of all possible coalitions (as sets).
    
    Example:
        >>> coalitions = generate_all_coalitions(['a', 'b'])
        >>> len(coalitions)  # 2^2 = 4 coalitions
        4
    """
    from itertools import combinations
    
    coalitions = []
    n = len(feature_names)
    
    for r in range(n + 1):
        for combo in combinations(feature_names, r):
            coalitions.append(set(combo))
    
    return coalitions


def sample_coalitions(
    feature_names: List[str],
    num_samples: int,
    exclude_feature: Optional[str] = None,
) -> List[Set[str]]:
    """Sample coalitions uniformly at random.
    
    Used for Monte Carlo Shapley value estimation.
    
    Args:
        feature_names: List of feature names.
        num_samples: Number of coalitions to sample.
        exclude_feature: Feature to exclude from sampling (for Shapley).
    
    Returns:
        List of sampled coalitions.
    """
    if exclude_feature is not None:
        available_features = [f for f in feature_names if f != exclude_feature]
    else:
        available_features = feature_names
    
    n = len(available_features)
    coalitions = []
    
    for _ in range(num_samples):
        # Sample coalition size uniformly
        size = np.random.randint(0, n + 1)
        # Sample features for coalition
        if size > 0:
            sampled = set(np.random.choice(
                available_features, size=size, replace=False
            ).tolist())
        else:
            sampled = set()
        coalitions.append(sampled)
    
    return coalitions


# Default feature groups for skeleton data
DEFAULT_SPATIAL_FEATURES = [
    "left_arm", "right_arm", "left_leg", "right_leg", "torso", "head"
]

DEFAULT_TEMPORAL_FEATURES = [
    "frames_0_15", "frames_16_31", "frames_32_47", "frames_48_63"
]


def get_feature_group_mask(
    feature_group: str,
    batch_size: int,
    temporal_frames: int = 64,
    num_joints: int = 25,
    num_persons: int = 2,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Get mask for a named feature group.
    
    Args:
        feature_group: Name of feature group (body part or temporal segment).
        batch_size: Batch size.
        temporal_frames: Number of temporal frames.
        num_joints: Number of joints.
        num_persons: Number of persons.
        device: Device for the mask tensor.
    
    Returns:
        Boolean mask of shape (B, T, V, M).
    """
    # Check if it's a body part
    if feature_group in ["left_arm", "right_arm", "left_leg", "right_leg", 
                         "torso", "head", "upper_body", "lower_body", "arms", "legs"]:
        return spatial_mask(
            batch_size, temporal_frames, num_joints, num_persons,
            body_parts=[feature_group], keep=True, device=device
        )
    
    # Check if it's a temporal segment
    if feature_group.startswith("frames_"):
        parts = feature_group.split("_")
        start = int(parts[1])
        end = int(parts[2]) + 1  # Inclusive end
        frames_to_keep = list(range(start, min(end, temporal_frames)))
        
        return create_coalition_mask(
            batch_size, temporal_frames, num_joints, num_persons,
            frames_to_keep=frames_to_keep, device=device
        )
    
    raise ValueError(f"Unknown feature group: {feature_group}")
