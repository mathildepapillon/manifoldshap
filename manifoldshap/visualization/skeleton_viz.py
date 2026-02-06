"""Skeleton visualization utilities for motion data.

This module provides functions to visualize 3D skeleton sequences for
the Lie VAE model, comparing input sequences with reconstructions.
Supports multiple datasets: NTU RGB+D, H36M, 3DPW, CMU Mocap.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import Tuple, Optional, Union
import torch


# NTU RGB+D skeleton bone connections (25 joints, 0-indexed)
NTU_BONE_CONNECTIONS = [
    (0, 1), (1, 20), (2, 20), (3, 2), (4, 20), (5, 4), (6, 5),
    (7, 6), (8, 20), (9, 8), (10, 9), (11, 10), (12, 0),
    (13, 12), (14, 13), (15, 14), (16, 0), (17, 16), (18, 17),
    (19, 18), (21, 7), (22, 7), (23, 11), (24, 11)
]

# H36M skeleton bone connections (22 joints, 0-indexed)
# Based on empirical analysis of joint positions from GGMotion H36M data
# Body parts mapping: 0-3=left_leg, 4-7=right_leg, 8-11=left_arm, 12-16=right_arm, 17-21=other
#
# Note: After examining actual joint positions, the structure is:
# - Joints 0-3: Left leg chain (hip->knee->ankle->foot)
# - Joints 4-7: Right leg chain (hip->knee->ankle->foot)  
# - Joints 8-11: Likely spine/torso and left shoulder region
# - Joints 12-16: Right arm (extended, large distances)
# - Joints 17-21: Left arm (extended, large distances)
H36M_BONE_CONNECTIONS = [
    # Left leg (joints 0-3) - clear chain from distances
    (0, 1),    # L.Hip -> L.Knee (dist ~4.5)
    (1, 2),    # L.Knee -> L.Ankle (dist ~1.7)
    (2, 3),    # L.Ankle -> L.Foot (dist ~0.9)
    
    # Right leg (joints 4-7) - clear chain from distances
    (4, 5),    # R.Hip -> R.Knee (dist ~4.5)
    (5, 6),    # R.Knee -> R.Ankle (dist ~1.7)
    (6, 7),    # R.Ankle -> R.Foot (dist ~0.9)
    
    # Torso/spine (joints 8-10) - small distances, central location
    (8, 9),    # Pelvis/base -> Thorax (dist ~2.6)
    (9, 10),   # Thorax -> Neck/Head (dist ~3.2)
    
    # Connect legs to pelvis (joint 8 appears to be pelvis/spine_base)
    (8, 0),    # Pelvis -> L.Hip
    (8, 4),    # Pelvis -> R.Hip
    
    # Right arm (joints 12-16) - extended to the right
    (10, 12),  # Neck/Shoulder_area -> R.Shoulder (or direct from thorax)
    (12, 13),  # R.Shoulder -> R.Elbow (dist ~13.5)
    (13, 14),  # R.Elbow -> R.Wrist (dist ~12.1)
    (14, 15),  # R.Wrist -> R.Hand (dist ~4.4)
    (15, 16),  # R.Hand -> R.Hand_tip (dist ~4.2)
    
    # Left arm (joints 17-21) - extended to the left
    (10, 17),  # Neck/Shoulder_area -> L.Shoulder
    (17, 18),  # L.Shoulder -> L.Elbow (dist ~13.4)
    (18, 19),  # L.Elbow -> L.Wrist (dist ~14.5)
    (19, 20),  # L.Wrist -> L.Hand (dist ~8.5)
    (20, 21),  # L.Hand -> L.Hand_tip (dist ~10.1)
    
    # Joint 11 appears disconnected (dist 9.5 from joint 10) - might be head or outlier
    (10, 11),  # Head/top connection
]

# 3DPW skeleton bone connections (23 joints, 0-indexed)
# SMPL skeleton structure - derived from actual joint position analysis
TDPW_BONE_CONNECTIONS = [
    # Spine and head (4 bones)
    (5, 8),    # Upper spine -> Thorax
    (2, 5),    # Pelvis -> Upper spine
    (8, 11),   # Thorax -> Neck
    (11, 14),  # Neck -> Head
    # Left arm (5 bones)
    (11, 12),  # Neck -> L.Shoulder
    (12, 15),  # L.Shoulder -> L.Upper arm
    (15, 17),  # L.Upper arm -> L.Elbow
    (17, 19),  # L.Elbow -> L.Wrist
    (19, 21),  # L.Wrist -> L.Hand
    # Right arm (5 bones)
    (11, 13),  # Neck -> R.Shoulder
    (13, 16),  # R.Shoulder -> R.Upper arm
    (16, 18),  # R.Upper arm -> R.Elbow
    (18, 20),  # R.Elbow -> R.Wrist
    (20, 22),  # R.Wrist -> R.Hand
    # Left leg (4 bones)
    (2, 0),    # Pelvis -> L.Hip
    (0, 3),    # L.Hip -> L.Knee
    (3, 6),    # L.Knee -> L.Ankle
    (6, 9),    # L.Ankle -> L.Foot
    # Right leg (4 bones)
    (2, 1),    # Pelvis -> R.Hip
    (1, 4),    # R.Hip -> R.Knee
    (4, 7),    # R.Knee -> R.Ankle
    (7, 10),   # R.Ankle -> R.Foot
]

# CMU Mocap skeleton bone connections (25 joints, 0-indexed)
# Complete structure derived from actual joint position analysis
CMU_BONE_CONNECTIONS = [
    # Head and neck (4 bones)
    (11, 12),  # Upper neck -> Head
    (10, 11),  # Mid neck -> Upper neck
    (9, 10),   # Neck base -> Mid neck
    (8, 9),    # Spine -> Neck base
    # Right arm (6 bones)
    (9, 13),   # Neck -> R.Shoulder
    (13, 14),  # R.Shoulder -> R.Upper arm
    (14, 15),  # R.Upper arm -> R.Elbow
    (15, 16),  # R.Elbow -> R.Wrist
    (16, 17),  # R.Wrist -> R.Hand1
    (16, 18),  # R.Wrist -> R.Hand2
    # Left arm (6 bones)
    (9, 19),   # Neck -> L.Shoulder
    (19, 20),  # L.Shoulder -> L.Upper arm
    (20, 21),  # L.Upper arm -> L.Elbow
    (21, 22),  # L.Elbow -> L.Wrist
    (22, 23),  # L.Wrist -> L.Hand1
    (22, 24),  # L.Wrist -> L.Hand2
    # Right leg (4 bones)
    (8, 0),    # Spine -> R.Hip
    (0, 1),    # R.Hip -> R.Knee
    (1, 2),    # R.Knee -> R.Ankle
    (2, 3),    # R.Ankle -> R.Foot
    # Left leg (4 bones)
    (8, 4),    # Spine -> L.Hip
    (4, 5),    # L.Hip -> L.Knee
    (5, 6),    # L.Knee -> L.Ankle
    (6, 7),    # L.Ankle -> L.Foot
]

# NTU RGB+D 60 action classes
NTU_ACTION_NAMES = {
    1: "drink water", 2: "eat meal/snack", 3: "brushing teeth", 4: "brushing hair",
    5: "drop", 6: "pickup", 7: "throw", 8: "sitting down",
    9: "standing up", 10: "clapping", 11: "reading", 12: "writing",
    13: "tear up paper", 14: "wear jacket", 15: "take off jacket", 16: "wear a shoe",
    17: "take off a shoe", 18: "wear on glasses", 19: "take off glasses", 20: "put on a hat/cap",
    21: "take off a hat/cap", 22: "cheer up", 23: "hand waving", 24: "kicking something",
    25: "reach into pocket", 26: "hopping", 27: "jump up", 28: "make a phone call",
    29: "playing with phone/tablet", 30: "typing on a keyboard", 31: "pointing to something",
    32: "taking a selfie", 33: "check time", 34: "rub two hands together",
    35: "nod head/bow", 36: "shake head", 37: "wipe face", 38: "salute",
    39: "put the palms together", 40: "cross hands in front", 41: "sneeze/cough",
    42: "staggering", 43: "falling", 44: "touch head", 45: "touch chest",
    46: "touch back", 47: "touch neck", 48: "nausea or vomiting",
    49: "use a fan", 50: "punching/slapping", 51: "kicking other person",
    52: "pushing other person", 53: "pat on back", 54: "point finger at other person",
    55: "hugging other person", 56: "giving something", 57: "touch other person's pocket",
    58: "handshaking", 59: "walking towards each other", 60: "walking apart"
}


def get_action_name(action_id: int) -> str:
    """Get action name from action ID.
    
    Args:
        action_id: Action ID (0-59 or 1-60).
    
    Returns:
        Action name string.
    """
    # Handle both 0-indexed and 1-indexed action IDs
    if action_id in NTU_ACTION_NAMES:
        return NTU_ACTION_NAMES[action_id]
    elif action_id + 1 in NTU_ACTION_NAMES:
        return NTU_ACTION_NAMES[action_id + 1]
    else:
        return f"action_{action_id}"


def reshape_pose(pose_flat: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Reshape flattened pose data to joint coordinates.
    
    Supports multiple datasets:
    - NTU/CMU: 75 dims = 25 joints × 3
    - 3DPW: 69 dims = 23 joints × 3
    - H36M: 66 dims = 22 joints × 3
    
    Args:
        pose_flat: Flattened pose data of shape (D,) or (T, D) or (B, T, D)
                   where D ∈ {66, 69, 75}.
    
    Returns:
        Joint coordinates of shape (N, 3) or (T, N, 3) or (B, T, N, 3)
        where N is the number of joints.
    """
    # Convert to numpy if tensor
    if isinstance(pose_flat, torch.Tensor):
        pose_flat = pose_flat.detach().cpu().numpy()
    
    # Determine input shape and number of joints
    original_shape = pose_flat.shape
    
    # Auto-detect number of joints from last dimension
    last_dim = original_shape[-1]
    if last_dim == 75:
        num_joints = 25  # NTU or CMU
    elif last_dim == 69:
        num_joints = 23  # 3DPW
    elif last_dim == 66:
        num_joints = 22  # H36M
    else:
        raise ValueError(f"Unsupported dimension: {last_dim}. Expected 66, 69, or 75.")
    
    if len(original_shape) == 1:
        # (D,) -> (N, 3)
        return pose_flat.reshape(num_joints, 3)
    elif len(original_shape) == 2:
        # (T, D) -> (T, N, 3)
        return pose_flat.reshape(original_shape[0], num_joints, 3)
    elif len(original_shape) == 3:
        # (B, T, D) -> (B, T, N, 3)
        return pose_flat.reshape(original_shape[0], original_shape[1], num_joints, 3)
    else:
        raise ValueError(f"Unsupported shape: {original_shape}")


def compute_axis_limits(joints_3d: np.ndarray, padding: float = 0.2) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """Compute consistent axis limits for 3D skeleton plots.
    
    Args:
        joints_3d: Joint coordinates of shape (25, 3) or (T, 25, 3).
        padding: Padding factor around the skeleton (default: 0.2).
    
    Returns:
        Tuple of (xlim, ylim, zlim) where each is (min, max).
    """
    # Flatten to (N, 3) if needed
    if joints_3d.ndim == 3:
        joints_3d = joints_3d.reshape(-1, 3)
    
    # Compute ranges
    min_coords = joints_3d.min(axis=0)
    max_coords = joints_3d.max(axis=0)
    ranges = max_coords - min_coords
    
    # Add padding
    padding_amount = ranges * padding
    min_coords -= padding_amount
    max_coords += padding_amount
    
    # Ensure minimum range for very static poses
    min_range = 0.5
    for i in range(3):
        if max_coords[i] - min_coords[i] < min_range:
            center = (max_coords[i] + min_coords[i]) / 2
            min_coords[i] = center - min_range / 2
            max_coords[i] = center + min_range / 2
    
    xlim = (min_coords[0], max_coords[0])
    ylim = (min_coords[1], max_coords[1])
    zlim = (min_coords[2], max_coords[2])
    
    return xlim, ylim, zlim


def plot_skeleton_frame(
    joints_3d: np.ndarray,
    ax: Axes3D,
    bone_connections: Optional[list] = None,
    color_joints: str = 'red',
    color_bones: str = 'blue',
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    zlim: Optional[Tuple[float, float]] = None,
    elev: float = 15,
    azim: float = 45,
    dataset_type: str = 'ntu',
) -> None:
    """Plot a single skeleton frame in 3D.
    
    Data format: joints_3d has shape (N, 3) where columns are [x, y, z].
    We remap to plot coordinates: plot_x=data_x, plot_y=data_z, plot_z=data_y
    This makes the skeleton stand upright with Z pointing up.
    
    Args:
        joints_3d: Joint coordinates of shape (N, 3) with columns [x, y, z].
        ax: Matplotlib 3D axis to plot on.
        bone_connections: List of (i, j) bone connections. If None, auto-selected by dataset_type.
        color_joints: Color for joint markers.
        color_bones: Color for bone lines.
        xlim: X-axis limits (min, max). If None, computed automatically.
        ylim: Y-axis limits (min, max). If None, computed automatically.
        zlim: Z-axis limits (min, max). If None, computed automatically.
        elev: Elevation angle for 3D view.
        azim: Azimuth angle for 3D view.
        dataset_type: Dataset type ('ntu', 'h36m', '3dpw', 'cmu') for auto-selecting bones.
    """
    if bone_connections is None:
        if dataset_type == 'h36m':
            bone_connections = H36M_BONE_CONNECTIONS
        elif dataset_type in ['3dpw', 'tdpw']:
            bone_connections = TDPW_BONE_CONNECTIONS
        elif dataset_type == 'cmu':
            bone_connections = CMU_BONE_CONNECTIONS
        else:
            bone_connections = NTU_BONE_CONNECTIONS
    
    # Remap coordinates: plot_x=data_x, plot_y=data_z, plot_z=data_y
    # This makes Z point upward (vertical axis)
    plot_x = joints_3d[:, 0]  # X stays X (left-right)
    plot_y = joints_3d[:, 2]  # Z becomes Y (depth/forward-back)
    plot_z = joints_3d[:, 1]  # Y becomes Z (up-down, vertical)
    
    # Plot bones (lines connecting joints)
    for i, j in bone_connections:
        xs = [plot_x[i], plot_x[j]]
        ys = [plot_y[i], plot_y[j]]
        zs = [plot_z[i], plot_z[j]]
        ax.plot(xs, ys, zs, color=color_bones, linewidth=2, alpha=0.7)
    
    # Plot joints (smaller markers for better visibility)
    ax.scatter(
        plot_x,
        plot_y,
        plot_z,
        c=color_joints,
        s=8,  # Reduced from 20 to 8
        alpha=0.8,
        edgecolors='black',
        linewidths=0.3,
    )
    
    # Set axis limits (need to remap limits too)
    if xlim is None or ylim is None or zlim is None:
        xlim_auto, ylim_auto, zlim_auto = compute_axis_limits(joints_3d)
        # Remap limits: xlim stays, ylim<->zlim swap
        xlim = xlim or xlim_auto
        ylim = ylim or zlim_auto  # Use Z limits for Y axis
        zlim = zlim or ylim_auto  # Use Y limits for Z axis
    
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_zlim(zlim)
    
    # Set view angle
    ax.view_init(elev=elev, azim=azim)
    
    # Set labels
    ax.set_xlabel('X')
    ax.set_ylabel('Z')  # Now showing Z (depth)
    ax.set_zlabel('Y')  # Now showing Y (height, vertical)
    
    # Remove grid for cleaner look
    ax.grid(False)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False


def create_skeleton_figure(
    input_seq: Union[np.ndarray, torch.Tensor],
    recon_seq: Union[np.ndarray, torch.Tensor],
    num_frames: int = 10,
    figsize: Tuple[int, int] = (20, 6),
    elev: float = 15,
    azim: float = 45,
    action_label: Optional[str] = None,
    dataset_type: str = 'ntu',
    bone_connections: Optional[list] = None,
) -> plt.Figure:
    """Create a figure comparing input and reconstruction sequences.
    
    Creates a 3-row figure:
    - Row 1: Input sequence (green)
    - Row 2: Reconstruction sequence (red)
    - Row 3: Overlay of both (green=input, red=reconstruction)
    
    Args:
        input_seq: Input sequence of shape (T, D) or (T, N, 3) where D ∈ {66, 69, 75}.
        recon_seq: Reconstructed sequence of shape (T, D) or (T, N, 3).
        num_frames: Number of frames to display (evenly spaced).
        figsize: Figure size (width, height).
        elev: Elevation angle for 3D view.
        azim: Azimuth angle for 3D view.
        action_label: Optional action label to display in title.
        dataset_type: Dataset type ('ntu', 'h36m', '3dpw', 'cmu') for bone connections.
        bone_connections: Manual bone connections (overrides dataset_type).
    
    Returns:
        Matplotlib figure object.
    """
    # Auto-select bone connections
    if bone_connections is None:
        if dataset_type == 'h36m':
            bone_connections = H36M_BONE_CONNECTIONS
        elif dataset_type in ['3dpw', 'tdpw']:
            bone_connections = TDPW_BONE_CONNECTIONS
        elif dataset_type == 'cmu':
            bone_connections = CMU_BONE_CONNECTIONS
        else:
            bone_connections = NTU_BONE_CONNECTIONS
    
    # Reshape if needed (handles 66, 69, or 75 dims automatically)
    if input_seq.shape[-1] in [66, 69, 75]:
        input_seq = reshape_pose(input_seq)
    if recon_seq.shape[-1] in [66, 69, 75]:
        recon_seq = reshape_pose(recon_seq)
    
    # Convert to numpy
    if isinstance(input_seq, torch.Tensor):
        input_seq = input_seq.detach().cpu().numpy()
    if isinstance(recon_seq, torch.Tensor):
        recon_seq = recon_seq.detach().cpu().numpy()
    
    T = input_seq.shape[0]
    
    # Select evenly spaced frames
    if T <= num_frames:
        frame_indices = list(range(T))
        num_frames = T
    else:
        frame_indices = np.linspace(0, T - 1, num_frames, dtype=int)
    
    # Compute consistent axis limits across all frames
    all_joints = np.concatenate([input_seq, recon_seq], axis=0)
    xlim, ylim, zlim = compute_axis_limits(all_joints)
    
    # Create figure with subplots (3 rows now)
    fig = plt.figure(figsize=figsize)
    
    # Prepare titles with action label
    if action_label:
        input_title = f'Input ({action_label})'
        recon_title = f'Reconstruction ({action_label})'
        overlay_title = f'Overlay ({action_label})'
    else:
        input_title = 'Input'
        recon_title = 'Reconstruction'
        overlay_title = 'Overlay'
    
    # Plot input sequence (row 1)
    for i, frame_idx in enumerate(frame_indices):
        ax = fig.add_subplot(3, num_frames, i + 1, projection='3d')
        plot_skeleton_frame(
            input_seq[frame_idx],
            ax,
            bone_connections=bone_connections,
            xlim=xlim,
            ylim=ylim,
            zlim=zlim,
            elev=elev,
            azim=azim,
            color_joints='darkgreen',
            color_bones='green',
            dataset_type=dataset_type,
        )
        if i == 0:
            ax.set_title(input_title, fontsize=10, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_zlabel('')
    
    # Plot reconstruction sequence (row 2)
    for i, frame_idx in enumerate(frame_indices):
        ax = fig.add_subplot(3, num_frames, num_frames + i + 1, projection='3d')
        plot_skeleton_frame(
            recon_seq[frame_idx],
            ax,
            bone_connections=bone_connections,
            xlim=xlim,
            ylim=ylim,
            zlim=zlim,
            elev=elev,
            azim=azim,
            color_joints='darkred',
            color_bones='red',
            dataset_type=dataset_type,
        )
        if i == 0:
            ax.set_title(recon_title, fontsize=10, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_zlabel('')
    
    # Plot overlay sequence (row 3)
    for i, frame_idx in enumerate(frame_indices):
        ax = fig.add_subplot(3, num_frames, 2 * num_frames + i + 1, projection='3d')
        
        # Plot input first (green, slightly transparent)
        plot_skeleton_frame(
            input_seq[frame_idx],
            ax,
            bone_connections=bone_connections,
            xlim=xlim,
            ylim=ylim,
            zlim=zlim,
            elev=elev,
            azim=azim,
            color_joints='darkgreen',
            color_bones='green',
            dataset_type=dataset_type,
        )
        
        # Plot reconstruction on top (red, slightly transparent)
        # We need to manually plot since plot_skeleton_frame would clear the axis
        joints_3d = recon_seq[frame_idx]
        
        # Remap coordinates for overlay (same as in plot_skeleton_frame)
        plot_x = joints_3d[:, 0]
        plot_y = joints_3d[:, 2]
        plot_z = joints_3d[:, 1]
        
        # Plot bones
        for bone_i, bone_j in bone_connections:
            xs = [plot_x[bone_i], plot_x[bone_j]]
            ys = [plot_y[bone_i], plot_y[bone_j]]
            zs = [plot_z[bone_i], plot_z[bone_j]]
            ax.plot(xs, ys, zs, color='red', linewidth=2, alpha=0.7)
        
        # Plot joints
        ax.scatter(
            plot_x,
            plot_y,
            plot_z,
            c='darkred',
            s=8,
            alpha=0.8,
            edgecolors='black',
            linewidths=0.3,
        )
        
        if i == 0:
            ax.set_title(overlay_title, fontsize=10, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_zlabel('')
    
    plt.tight_layout()
    return fig


def plot_sequence_comparison(
    input_seq: Union[np.ndarray, torch.Tensor],
    recon_seq: Union[np.ndarray, torch.Tensor],
    num_frames: int = 10,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (20, 6),
    elev: float = 15,
    azim: float = 45,
    show: bool = False,
    action_label: Optional[str] = None,
    dataset_type: str = 'ntu',
    bone_connections: Optional[list] = None,
) -> plt.Figure:
    """Plot comparison of input and reconstruction sequences.
    
    Creates a 3-row figure:
    - Row 1: Input sequence (green)
    - Row 2: Reconstruction sequence (red)
    - Row 3: Overlay of both for easy comparison
    
    Args:
        input_seq: Input sequence of shape (T, D) or (T, N, 3) where D ∈ {66, 69, 75}.
        recon_seq: Reconstructed sequence of shape (T, D) or (T, N, 3).
        num_frames: Number of frames to display (evenly spaced).
        save_path: Path to save the figure. If None, figure is not saved.
        figsize: Figure size (width, height).
        elev: Elevation angle for 3D view.
        azim: Azimuth angle for 3D view.
        show: Whether to display the figure.
        action_label: Optional action label to display in title.
        dataset_type: Dataset type ('ntu', 'h36m', '3dpw', 'cmu').
        bone_connections: Manual bone connections (overrides dataset_type).
    
    Returns:
        Matplotlib figure object.
    """
    fig = create_skeleton_figure(
        input_seq=input_seq,
        recon_seq=recon_seq,
        num_frames=num_frames,
        figsize=figsize,
        elev=elev,
        azim=azim,
        action_label=action_label,
        dataset_type=dataset_type,
        bone_connections=bone_connections,
    )
    
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    if show:
        plt.show()
    
    return fig
