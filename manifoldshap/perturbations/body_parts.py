"""Body part definitions for NTU RGB+D skeleton.

This module defines anatomical groupings of skeleton joints for
coalition-based perturbations in Shapley value computation.
"""

from typing import Dict, List, Set

# NTU RGB+D skeleton joint indices (1-indexed as per original NTU format)
# We convert to 0-indexed for Python
BODY_PARTS: Dict[str, List[int]] = {
    # Head
    "head": [3],  # Joint 4: Head (0-indexed: 3)
    
    # Torso/Spine
    "torso": [0, 1, 2, 20],  # Joints 1, 2, 3, 21 (spine base, spine mid, neck, spine)
    
    # Left arm
    "left_arm": [4, 5, 6, 7, 21, 22],  # Joints 5-8, 22-23 (shoulder to hand + fingers)
    
    # Right arm
    "right_arm": [8, 9, 10, 11, 23, 24],  # Joints 9-12, 24-25 (shoulder to hand + fingers)
    
    # Left leg
    "left_leg": [12, 13, 14, 15],  # Joints 13-16 (hip to foot)
    
    # Right leg
    "right_leg": [16, 17, 18, 19],  # Joints 17-20 (hip to foot)
}

# Grouped body parts for coarser analysis
BODY_REGIONS: Dict[str, List[int]] = {
    "upper_body": BODY_PARTS["head"] + BODY_PARTS["torso"] + BODY_PARTS["left_arm"] + BODY_PARTS["right_arm"],
    "lower_body": BODY_PARTS["left_leg"] + BODY_PARTS["right_leg"],
    "left_side": BODY_PARTS["left_arm"] + BODY_PARTS["left_leg"],
    "right_side": BODY_PARTS["right_arm"] + BODY_PARTS["right_leg"],
    "arms": BODY_PARTS["left_arm"] + BODY_PARTS["right_arm"],
    "legs": BODY_PARTS["left_leg"] + BODY_PARTS["right_leg"],
}

# All joints
ALL_JOINTS: List[int] = list(range(25))

# ============================================================================
# Human 3.6M skeleton joint indices (22 joints after GGMotion filtering)
# ============================================================================
# H36M filters out 10 joints from the original 32-joint skeleton.
# Based on empirical analysis of actual joint positions from GGMotion data:
#
# Joints 0-3: Left leg (hip, knee, ankle, foot)
# Joints 4-7: Right leg (hip, knee, ankle, foot)
# Joints 8-11: Torso/spine region (pelvis, thorax, neck/head, head_top)
# Joints 12-16: Right arm (shoulder, elbow, wrist, hand, hand_tip)
# Joints 17-21: Left arm (shoulder, elbow, wrist, hand, hand_tip)
#
H36M_BODY_PARTS: Dict[str, List[int]] = {
    # Head and spine
    "head": [10, 11],  # Neck/head area
    "spine": [8, 9],   # Pelvis, thorax
    
    # Arms - corrected based on actual joint positions
    "left_arm": [17, 18, 19, 20, 21],   # Shoulder, elbow, wrist, hand, hand_tip
    "right_arm": [12, 13, 14, 15, 16],  # Shoulder, elbow, wrist, hand, hand_tip
    
    # Legs
    "left_leg": [0, 1, 2, 3],   # Hip, knee, ankle, foot
    "right_leg": [4, 5, 6, 7],  # Hip, knee, ankle, foot
}

# Grouped body parts for H36M
H36M_BODY_REGIONS: Dict[str, List[int]] = {
    "upper_body": H36M_BODY_PARTS["head"] + H36M_BODY_PARTS["spine"] + 
                  H36M_BODY_PARTS["left_arm"] + H36M_BODY_PARTS["right_arm"],
    "lower_body": H36M_BODY_PARTS["left_leg"] + H36M_BODY_PARTS["right_leg"],
    "left_side": H36M_BODY_PARTS["left_arm"] + H36M_BODY_PARTS["left_leg"],
    "right_side": H36M_BODY_PARTS["right_arm"] + H36M_BODY_PARTS["right_leg"],
    "arms": H36M_BODY_PARTS["left_arm"] + H36M_BODY_PARTS["right_arm"],
    "legs": H36M_BODY_PARTS["left_leg"] + H36M_BODY_PARTS["right_leg"],
}

# All H36M joints
H36M_ALL_JOINTS: List[int] = list(range(22))


def get_body_part_joints(part_name: str, dataset: str = 'ntu') -> List[int]:
    """Get joint indices for a named body part.
    
    Args:
        part_name: Name of body part ('head', 'torso', 'left_arm', etc.)
                   or region ('upper_body', 'arms', etc.)
        dataset: Dataset type ('ntu' or 'h36m'). Default: 'ntu'.
    
    Returns:
        List of joint indices (0-indexed).
    
    Raises:
        ValueError: If part_name is not recognized.
    
    Example:
        >>> get_body_part_joints('left_arm')
        [4, 5, 6, 7, 21, 22]
        >>> get_body_part_joints('left_arm', dataset='h36m')
        [12, 13, 14, 15, 16]
    """
    if dataset.lower() == 'h36m':
        body_parts = H36M_BODY_PARTS
        body_regions = H36M_BODY_REGIONS
        all_joints = H36M_ALL_JOINTS
    else:  # Default to NTU
        body_parts = BODY_PARTS
        body_regions = BODY_REGIONS
        all_joints = ALL_JOINTS
    
    if part_name in body_parts:
        return body_parts[part_name]
    elif part_name in body_regions:
        return body_regions[part_name]
    elif part_name == "all":
        return all_joints
    else:
        raise ValueError(
            f"Unknown body part: {part_name}. "
            f"Available parts: {list(body_parts.keys())}, "
            f"Available regions: {list(body_regions.keys())}"
        )


def get_complementary_joints(part_name: str, dataset: str = 'ntu') -> List[int]:
    """Get joints NOT in the specified body part.
    
    Useful for creating masks where we keep everything except a body part.
    
    Args:
        part_name: Name of body part or region.
        dataset: Dataset type ('ntu' or 'h36m'). Default: 'ntu'.
    
    Returns:
        List of joint indices not in the specified part.
    
    Example:
        >>> len(get_complementary_joints('left_arm'))  # 25 - 6 = 19
        19
        >>> len(get_complementary_joints('left_arm', dataset='h36m'))  # 22 - 5 = 17
        17
    """
    all_joints = H36M_ALL_JOINTS if dataset.lower() == 'h36m' else ALL_JOINTS
    part_joints = set(get_body_part_joints(part_name, dataset=dataset))
    return [j for j in all_joints if j not in part_joints]


def get_multiple_body_parts(part_names: List[str], dataset: str = 'ntu') -> List[int]:
    """Get joint indices for multiple body parts.
    
    Args:
        part_names: List of body part or region names.
        dataset: Dataset type ('ntu' or 'h36m'). Default: 'ntu'.
    
    Returns:
        List of unique joint indices from all specified parts.
    
    Example:
        >>> joints = get_multiple_body_parts(['left_arm', 'right_arm'])
        >>> len(set(joints))  # 12 unique joints for both arms
        12
        >>> joints = get_multiple_body_parts(['left_arm', 'right_arm'], dataset='h36m')
        >>> len(set(joints))  # 10 unique joints for both arms in H36M
        10
    """
    joints: Set[int] = set()
    for name in part_names:
        joints.update(get_body_part_joints(name, dataset=dataset))
    return sorted(list(joints))


# Joint name mapping for visualization (NTU RGB+D)
JOINT_NAMES: Dict[int, str] = {
    0: "base_spine",
    1: "mid_spine",
    2: "neck",
    3: "head",
    4: "left_shoulder",
    5: "left_elbow",
    6: "left_wrist",
    7: "left_hand",
    8: "right_shoulder",
    9: "right_elbow",
    10: "right_wrist",
    11: "right_hand",
    12: "left_hip",
    13: "left_knee",
    14: "left_ankle",
    15: "left_foot",
    16: "right_hip",
    17: "right_knee",
    18: "right_ankle",
    19: "right_foot",
    20: "spine",
    21: "left_hand_tip",
    22: "left_thumb",
    23: "right_hand_tip",
    24: "right_thumb",
}

# Joint name mapping for H36M (22 joints after GGMotion filtering)
# Mapped from original 32-joint indices [2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 21, 22, 25, 26, 27, 29, 30]
H36M_JOINT_NAMES: Dict[int, str] = {
    0: "left_hip",        # Original joint 2
    1: "left_knee",       # Original joint 3
    2: "left_ankle",      # Original joint 4
    3: "left_foot",       # Original joint 5
    4: "right_hip",       # Original joint 7
    5: "spine_base",      # Original joint 8
    6: "thorax",          # Original joint 9
    7: "head",            # Original joint 10 (head_top/11 removed)
    8: "left_shoulder",   # Original joint 12
    9: "left_elbow",      # Original joint 13
    10: "left_wrist",     # Original joint 14
    11: "left_hand",      # Original joint 15 (hand tip 16 removed)
    12: "right_shoulder", # Original joint 17
    13: "right_elbow",    # Original joint 18
    14: "right_wrist",    # Original joint 19
    15: "right_hand",     # Original joint 21 (hand tip 20 removed)
    16: "unknown_16",     # Original joint 22
    17: "unknown_17",     # Original joint 25
    18: "unknown_18",     # Original joint 26
    19: "unknown_19",     # Original joint 27
    20: "unknown_20",     # Original joint 29
    21: "unknown_21",     # Original joint 30
}


def get_joint_name(joint_idx: int, dataset: str = 'ntu') -> str:
    """Get human-readable name for a joint index.
    
    Args:
        joint_idx: Joint index (0-indexed).
        dataset: Dataset type ('ntu' or 'h36m'). Default: 'ntu'.
    
    Returns:
        Human-readable joint name.
    
    Example:
        >>> get_joint_name(12)
        'left_hip'
        >>> get_joint_name(12, dataset='h36m')
        'left_shoulder'
    """
    joint_names = H36M_JOINT_NAMES if dataset.lower() == 'h36m' else JOINT_NAMES
    return joint_names.get(joint_idx, f"joint_{joint_idx}")
