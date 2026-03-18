"""Perturbation utilities for creating coalitions and measuring perturbation quality."""

from .drift_utils import (
    get_h36m_action_name,
    reshape_to_joints,
    mask_body_part,
    compute_centroid,
    compute_drift,
    compute_temporal_drift,
)
from .body_parts import (
    BODY_PARTS,
    BODY_REGIONS,
    ALL_JOINTS,
    JOINT_NAMES,
    get_body_part_joints,
    get_complementary_joints,
    get_multiple_body_parts,
    get_joint_name,
)
from .coalition import (
    create_coalition_mask,
    apply_mask,
    temporal_mask,
    spatial_mask,
    combined_mask,
    generate_all_coalitions,
    sample_coalitions,
    get_feature_group_mask,
    DEFAULT_SPATIAL_FEATURES,
    DEFAULT_TEMPORAL_FEATURES,
)

__all__ = [
    # Drift / perturbation quality metrics
    "get_h36m_action_name",
    "reshape_to_joints",
    "mask_body_part",
    "compute_centroid",
    "compute_drift",
    "compute_temporal_drift",
    # Body parts
    "BODY_PARTS",
    "BODY_REGIONS",
    "ALL_JOINTS",
    "JOINT_NAMES",
    "get_body_part_joints",
    "get_complementary_joints",
    "get_multiple_body_parts",
    "get_joint_name",
    # Coalition
    "create_coalition_mask",
    "apply_mask",
    "temporal_mask",
    "spatial_mask",
    "combined_mask",
    "generate_all_coalitions",
    "sample_coalitions",
    "get_feature_group_mask",
    "DEFAULT_SPATIAL_FEATURES",
    "DEFAULT_TEMPORAL_FEATURES",
]
