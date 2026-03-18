"""Utility functions for drift analysis."""

import numpy as np
import torch
from typing import List, Tuple

from ..perturbations.body_parts import H36M_BODY_PARTS, get_body_part_joints


# H36M action names (15 actions, 0-indexed)
H36M_ACTION_NAMES = {
    0: "Directions",
    1: "Discussion",
    2: "Eating",
    3: "Greeting",
    4: "Phoning",
    5: "Posing",
    6: "Purchases",
    7: "Sitting",
    8: "SittingDown",
    9: "Smoking",
    10: "TakingPhoto",
    11: "Waiting",
    12: "Walking",
    13: "WalkingDog",
    14: "WalkingTogether",
}


def get_h36m_action_name(action_id: int) -> str:
    """Get action name from action ID.
    
    Args:
        action_id: Action ID (0-14).
    
    Returns:
        Action name string.
    """
    return H36M_ACTION_NAMES.get(action_id, f"Action_{action_id}")


def reshape_to_joints(x_flat: np.ndarray) -> np.ndarray:
    """Reshape flat pose sequence to joint format.
    
    Args:
        x_flat: Flat pose sequence of shape (T, D) where D = num_joints * 3.
    
    Returns:
        Joint sequence of shape (T, num_joints, 3).
    """
    T, D = x_flat.shape
    num_joints = D // 3
    return x_flat.reshape(T, num_joints, 3)


def mask_body_part(
    x: np.ndarray,
    part_name: str,
    dataset: str = 'h36m'
) -> np.ndarray:
    """Mask a body part by setting its joint coordinates to -1.
    
    Args:
        x: Sequence of shape (T, D) where D = num_joints * 3.
        part_name: Body part name (e.g., 'left_arm', 'right_leg').
        dataset: Dataset type ('h36m' or 'ntu').
    
    Returns:
        Masked sequence with shape (T, D).
    """
    x_masked = x.copy()
    
    # Get joint indices for this body part
    joint_indices = get_body_part_joints(part_name, dataset=dataset)
    
    # Mask all coordinates for these joints
    for joint_idx in joint_indices:
        start_idx = joint_idx * 3
        end_idx = start_idx + 3
        x_masked[:, start_idx:end_idx] = -1.0
    
    return x_masked


def compute_centroid(
    x_joints: np.ndarray,
    joint_indices: List[int]
) -> np.ndarray:
    """Compute centroid of specified joints over time.
    
    Args:
        x_joints: Joint positions of shape (T, num_joints, 3).
        joint_indices: List of joint indices to include in centroid.
    
    Returns:
        Centroid positions of shape (T, 3).
    """
    # Extract joints and compute mean
    selected_joints = x_joints[:, joint_indices, :]  # (T, len(joint_indices), 3)
    centroid = selected_joints.mean(axis=1)  # (T, 3)
    return centroid


def compute_drift(
    x_perturbed: np.ndarray,
    x_reference: np.ndarray,
    joint_indices: List[int]
) -> float:
    """Compute drift (Euclidean distance) for specified joints, averaged over time.
    
    Args:
        x_perturbed: Perturbed sequence of shape (T, D).
        x_reference: Reference sequence of shape (T, D).
        joint_indices: List of joint indices to measure drift for.
    
    Returns:
        Mean drift (scalar).
    """
    # Reshape to joints
    x_pert_joints = reshape_to_joints(x_perturbed)  # (T, num_joints, 3)
    x_ref_joints = reshape_to_joints(x_reference)   # (T, num_joints, 3)
    
    # Extract specified joints
    x_pert_selected = x_pert_joints[:, joint_indices, :]  # (T, len(joint_indices), 3)
    x_ref_selected = x_ref_joints[:, joint_indices, :]    # (T, len(joint_indices), 3)
    
    # Compute Euclidean distance per joint per timestep
    diff = x_pert_selected - x_ref_selected  # (T, len(joint_indices), 3)
    distances = np.linalg.norm(diff, axis=2)  # (T, len(joint_indices))
    
    # Average over joints and time
    mean_drift = distances.mean()
    
    return float(mean_drift)


def compute_temporal_drift(
    x_perturbed: np.ndarray,
    x_reference: np.ndarray,
    joint_indices: List[int]
) -> np.ndarray:
    """Compute drift (Euclidean distance) for specified joints over time.
    
    Args:
        x_perturbed: Perturbed sequence of shape (T, D).
        x_reference: Reference sequence of shape (T, D).
        joint_indices: List of joint indices to measure drift for.
    
    Returns:
        Drift per timestep of shape (T,).
    """
    # Reshape to joints
    x_pert_joints = reshape_to_joints(x_perturbed)  # (T, num_joints, 3)
    x_ref_joints = reshape_to_joints(x_reference)   # (T, num_joints, 3)
    
    # Extract specified joints
    x_pert_selected = x_pert_joints[:, joint_indices, :]  # (T, len(joint_indices), 3)
    x_ref_selected = x_ref_joints[:, joint_indices, :]    # (T, len(joint_indices), 3)
    
    # Compute Euclidean distance per joint per timestep
    diff = x_pert_selected - x_ref_selected  # (T, len(joint_indices), 3)
    distances = np.linalg.norm(diff, axis=2)  # (T, len(joint_indices))
    
    # Average over joints (but not time)
    temporal_drift = distances.mean(axis=1)  # (T,)
    
    return temporal_drift
