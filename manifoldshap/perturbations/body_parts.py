"""Body part definitions for NTU RGB+D, H36M, CMU Mocap, and 3DPW skeletons.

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


# ============================================================================
# CMU Mocap skeleton joint indices (25 joints after GGMotion filtering)
# ============================================================================
# GGMotion filters the original 38-joint CMU skeleton down to 25 joints.
# Joint structure derived from CMU_BONE_CONNECTIONS in skeleton_viz.py:
#   0-3:   Right leg  (R.Hip, R.Knee, R.Ankle, R.Foot)
#   4-7:   Left leg   (L.Hip, L.Knee, L.Ankle, L.Foot)
#   8-11:  Torso/neck (Spine, Neck base, Mid neck, Upper neck)
#   12:    Head
#   13-18: Right arm  (R.Shoulder, R.Upper arm, R.Elbow, R.Wrist, R.Hand×2)
#   19-24: Left arm   (L.Shoulder, L.Upper arm, L.Elbow, L.Wrist, L.Hand×2)
#
CMU_BODY_PARTS: Dict[str, List[int]] = {
    "head": [12],
    "torso": [8, 9, 10, 11],
    "right_leg": [0, 1, 2, 3],
    "left_leg": [4, 5, 6, 7],
    "right_arm": [13, 14, 15, 16, 17, 18],
    "left_arm": [19, 20, 21, 22, 23, 24],
}

CMU_BODY_REGIONS: Dict[str, List[int]] = {
    "upper_body": CMU_BODY_PARTS["head"] + CMU_BODY_PARTS["torso"] +
                  CMU_BODY_PARTS["left_arm"] + CMU_BODY_PARTS["right_arm"],
    "lower_body": CMU_BODY_PARTS["left_leg"] + CMU_BODY_PARTS["right_leg"],
    "left_side": CMU_BODY_PARTS["left_arm"] + CMU_BODY_PARTS["left_leg"],
    "right_side": CMU_BODY_PARTS["right_arm"] + CMU_BODY_PARTS["right_leg"],
    "arms": CMU_BODY_PARTS["left_arm"] + CMU_BODY_PARTS["right_arm"],
    "legs": CMU_BODY_PARTS["left_leg"] + CMU_BODY_PARTS["right_leg"],
}

CMU_ALL_JOINTS: List[int] = list(range(25))

CMU_JOINT_NAMES: Dict[int, str] = {
    0: "right_hip",
    1: "right_knee",
    2: "right_ankle",
    3: "right_foot",
    4: "left_hip",
    5: "left_knee",
    6: "left_ankle",
    7: "left_foot",
    8: "spine",
    9: "neck_base",
    10: "mid_neck",
    11: "upper_neck",
    12: "head",
    13: "right_shoulder",
    14: "right_upper_arm",
    15: "right_elbow",
    16: "right_wrist",
    17: "right_hand_1",
    18: "right_hand_2",
    19: "left_shoulder",
    20: "left_upper_arm",
    21: "left_elbow",
    22: "left_wrist",
    23: "left_hand_1",
    24: "left_hand_2",
}

# ============================================================================
# 3DPW (SMPL) skeleton joint indices (23 joints after GGMotion filtering)
# ============================================================================
# GGMotion filters the 24-joint SMPL skeleton to 23 joints (drops joint 0).
# Joint structure derived from TDPW_BONE_CONNECTIONS in skeleton_viz.py:
#   0:     L.Hip      (pelvis → L.Hip)
#   1:     R.Hip      (pelvis → R.Hip)
#   2:     Pelvis
#   3:     L.Knee
#   4:     R.Knee
#   5:     Upper spine
#   6:     L.Ankle
#   7:     R.Ankle
#   8:     Thorax
#   9:     L.Foot
#   10:    R.Foot
#   11:    Neck
#   12:    L.Shoulder
#   13:    R.Shoulder
#   14:    Head
#   15:    L.Upper arm
#   16:    R.Upper arm
#   17:    L.Elbow
#   18:    R.Elbow
#   19:    L.Wrist
#   20:    R.Wrist
#   21:    L.Hand
#   22:    R.Hand
#
TDPW_BODY_PARTS: Dict[str, List[int]] = {
    "head": [14],
    "torso": [2, 5, 8, 11],        # Pelvis, Upper spine, Thorax, Neck
    "left_leg": [0, 3, 6, 9],      # L.Hip, L.Knee, L.Ankle, L.Foot
    "right_leg": [1, 4, 7, 10],    # R.Hip, R.Knee, R.Ankle, R.Foot
    "left_arm": [12, 15, 17, 19, 21],   # L.Shoulder, L.Upper arm, L.Elbow, L.Wrist, L.Hand
    "right_arm": [13, 16, 18, 20, 22],  # R.Shoulder, R.Upper arm, R.Elbow, R.Wrist, R.Hand
}

TDPW_BODY_REGIONS: Dict[str, List[int]] = {
    "upper_body": TDPW_BODY_PARTS["head"] + TDPW_BODY_PARTS["torso"] +
                  TDPW_BODY_PARTS["left_arm"] + TDPW_BODY_PARTS["right_arm"],
    "lower_body": TDPW_BODY_PARTS["left_leg"] + TDPW_BODY_PARTS["right_leg"],
    "left_side": TDPW_BODY_PARTS["left_arm"] + TDPW_BODY_PARTS["left_leg"],
    "right_side": TDPW_BODY_PARTS["right_arm"] + TDPW_BODY_PARTS["right_leg"],
    "arms": TDPW_BODY_PARTS["left_arm"] + TDPW_BODY_PARTS["right_arm"],
    "legs": TDPW_BODY_PARTS["left_leg"] + TDPW_BODY_PARTS["right_leg"],
}

TDPW_ALL_JOINTS: List[int] = list(range(23))

TDPW_JOINT_NAMES: Dict[int, str] = {
    0: "left_hip",
    1: "right_hip",
    2: "pelvis",
    3: "left_knee",
    4: "right_knee",
    5: "upper_spine",
    6: "left_ankle",
    7: "right_ankle",
    8: "thorax",
    9: "left_foot",
    10: "right_foot",
    11: "neck",
    12: "left_shoulder",
    13: "right_shoulder",
    14: "head",
    15: "left_upper_arm",
    16: "right_upper_arm",
    17: "left_elbow",
    18: "right_elbow",
    19: "left_wrist",
    20: "right_wrist",
    21: "left_hand",
    22: "right_hand",
}


def _get_dataset_tables(dataset: str):
    """Return (body_parts, body_regions, all_joints) dicts for a given dataset string."""
    d = dataset.lower()
    if d == 'h36m':
        return H36M_BODY_PARTS, H36M_BODY_REGIONS, H36M_ALL_JOINTS
    elif d == 'cmu':
        return CMU_BODY_PARTS, CMU_BODY_REGIONS, CMU_ALL_JOINTS
    elif d in ('3dpw', 'tdpw'):
        return TDPW_BODY_PARTS, TDPW_BODY_REGIONS, TDPW_ALL_JOINTS
    else:  # Default to NTU
        return BODY_PARTS, BODY_REGIONS, ALL_JOINTS


def get_body_part_joints(part_name: str, dataset: str = 'ntu') -> List[int]:
    """Get joint indices for a named body part.
    
    Args:
        part_name: Name of body part ('head', 'torso', 'left_arm', etc.)
                   or region ('upper_body', 'arms', etc.)
        dataset: Dataset type ('ntu', 'h36m', 'cmu', '3dpw'/'tdpw'). Default: 'ntu'.
    
    Returns:
        List of joint indices (0-indexed).
    
    Raises:
        ValueError: If part_name is not recognized.
    
    Example:
        >>> get_body_part_joints('left_arm')
        [4, 5, 6, 7, 21, 22]
        >>> get_body_part_joints('left_arm', dataset='h36m')
        [17, 18, 19, 20, 21]
        >>> get_body_part_joints('left_arm', dataset='cmu')
        [19, 20, 21, 22, 23, 24]
        >>> get_body_part_joints('left_arm', dataset='3dpw')
        [12, 15, 17, 19, 21]
    """
    body_parts, body_regions, all_joints = _get_dataset_tables(dataset)

    if part_name in body_parts:
        return body_parts[part_name]
    elif part_name in body_regions:
        return body_regions[part_name]
    elif part_name == "all":
        return all_joints
    else:
        raise ValueError(
            f"Unknown body part: '{part_name}' for dataset '{dataset}'. "
            f"Available parts: {list(body_parts.keys())}, "
            f"Available regions: {list(body_regions.keys())}"
        )


def get_complementary_joints(part_name: str, dataset: str = 'ntu') -> List[int]:
    """Get joints NOT in the specified body part.
    
    Useful for creating masks where we keep everything except a body part.
    
    Args:
        part_name: Name of body part or region.
        dataset: Dataset type ('ntu', 'h36m', 'cmu', '3dpw'/'tdpw'). Default: 'ntu'.
    
    Returns:
        List of joint indices not in the specified part.
    
    Example:
        >>> len(get_complementary_joints('left_arm'))  # 25 - 6 = 19
        19
        >>> len(get_complementary_joints('left_arm', dataset='h36m'))  # 22 - 5 = 17
        17
    """
    _, _, all_joints = _get_dataset_tables(dataset)
    part_joints = set(get_body_part_joints(part_name, dataset=dataset))
    return [j for j in all_joints if j not in part_joints]


def get_multiple_body_parts(part_names: List[str], dataset: str = 'ntu') -> List[int]:
    """Get joint indices for multiple body parts.
    
    Args:
        part_names: List of body part or region names.
        dataset: Dataset type ('ntu', 'h36m', 'cmu', '3dpw'/'tdpw'). Default: 'ntu'.
    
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
        dataset: Dataset type ('ntu', 'h36m', 'cmu', '3dpw'/'tdpw'). Default: 'ntu'.
    
    Returns:
        Human-readable joint name.
    
    Example:
        >>> get_joint_name(12)
        'left_hip'
        >>> get_joint_name(12, dataset='h36m')
        'left_shoulder'
        >>> get_joint_name(12, dataset='cmu')
        'head'
        >>> get_joint_name(12, dataset='3dpw')
        'left_shoulder'
    """
    d = dataset.lower()
    if d == 'h36m':
        joint_names = H36M_JOINT_NAMES
    elif d == 'cmu':
        joint_names = CMU_JOINT_NAMES
    elif d in ('3dpw', 'tdpw'):
        joint_names = TDPW_JOINT_NAMES
    else:
        joint_names = JOINT_NAMES
    return joint_names.get(joint_idx, f"joint_{joint_idx}")
