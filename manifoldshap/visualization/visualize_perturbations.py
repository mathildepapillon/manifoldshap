#!/usr/bin/env python3
"""Visualize skeleton sequences with on-manifold vs off-manifold SHAP perturbations.

This script creates comparison plots showing:
- Row 1: Original skeleton sequence (10 frames)
- Rows 2-4: On-manifold SHAP perturbations (different body parts/time segments)
- Rows 5-7: Off-manifold (regular) SHAP perturbations (same elements)

Usage:
    python scripts/visualize_perturbations.py \
        --vae-checkpoint work_dir/vae_ntu60/best_model.pt \
        --config configs/vae_ntu60.yaml \
        --sample-idx 0 \
        --output visualizations/
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from manifoldshap.data.feeder_ntu import Feeder
from manifoldshap.models import ManifoldVAE
from manifoldshap.perturbations import (
    spatial_mask,
    temporal_mask,
    apply_mask,
    get_body_part_joints,
    BODY_PARTS,
)
from manifoldshap.graph.ntu_rgb_d import inward

# NTU RGB+D skeleton bone connections (for visualization)
BONE_CONNECTIONS = [
    # Spine
    (0, 1), (1, 20), (20, 2), (2, 3),
    # Left arm
    (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (7, 22),
    # Right arm
    (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (11, 24),
    # Left leg
    (0, 12), (12, 13), (13, 14), (14, 15),
    # Right leg
    (0, 16), (16, 17), (17, 18), (18, 19),
]

# Colors for different body parts
BODY_PART_COLORS = {
    'torso': '#2E86AB',      # Blue
    'head': '#A23B72',       # Magenta
    'left_arm': '#F18F01',   # Orange
    'right_arm': '#C73E1D',  # Red
    'left_leg': '#3B1F2B',   # Dark
    'right_leg': '#44AF69',  # Green
}


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_vae(checkpoint_path: str, config: dict, device: torch.device) -> ManifoldVAE:
    """Load trained VAE model."""
    model_config = config['model']
    
    model = ManifoldVAE(
        in_channels=model_config['in_channels'],
        latent_dim=model_config['latent_dim'],
        hidden_dim=model_config['hidden_dim'],
        num_gcn_layers=model_config['num_gcn_layers'],
        temporal_frames=model_config['temporal_frames'],
        num_joints=model_config['num_joints'],
        num_persons=model_config['num_persons'],
        num_components=model_config['num_components'],
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model


def get_joint_color(joint_idx: int) -> str:
    """Get color for a joint based on body part membership."""
    for part_name, joints in BODY_PARTS.items():
        if joint_idx in joints:
            return BODY_PART_COLORS.get(part_name, '#808080')
    return '#808080'  # Gray default


def get_bone_color(joint1: int, joint2: int, masked_joints: Optional[set] = None) -> str:
    """Get color for a bone, considering masking."""
    if masked_joints is not None:
        if joint1 in masked_joints or joint2 in masked_joints:
            return '#CCCCCC'  # Light gray for masked
    
    # Color by the "child" joint (first in the connection)
    return get_joint_color(joint1)


def plot_skeleton_frame(
    ax: plt.Axes,
    skeleton: np.ndarray,
    frame_offset: float = 0.0,
    masked_joints: Optional[set] = None,
    alpha: float = 1.0,
    title: str = None,
):
    """Plot a single skeleton frame.
    
    Args:
        ax: Matplotlib 3D axes.
        skeleton: Joint positions of shape (25, 3) or (3, 25).
        frame_offset: X-axis offset for displaying multiple frames.
        masked_joints: Set of joint indices that are masked (shown in gray).
        alpha: Transparency.
        title: Optional title for this frame.
    """
    # Ensure shape is (25, 3)
    if skeleton.shape[0] == 3:
        skeleton = skeleton.T
    
    # Draw bones
    for j1, j2 in BONE_CONNECTIONS:
        if j1 < skeleton.shape[0] and j2 < skeleton.shape[0]:
            xs = [skeleton[j1, 0] + frame_offset, skeleton[j2, 0] + frame_offset]
            ys = [skeleton[j1, 1], skeleton[j2, 1]]
            zs = [skeleton[j1, 2], skeleton[j2, 2]]
            
            color = get_bone_color(j1, j2, masked_joints)
            line_alpha = 0.3 if (masked_joints and (j1 in masked_joints or j2 in masked_joints)) else alpha
            
            ax.plot(xs, ys, zs, color=color, linewidth=2, alpha=line_alpha)
    
    # Draw joints
    for j in range(skeleton.shape[0]):
        color = get_joint_color(j)
        size = 30
        joint_alpha = alpha
        
        if masked_joints and j in masked_joints:
            color = '#CCCCCC'
            joint_alpha = 0.3
        
        ax.scatter(
            skeleton[j, 0] + frame_offset,
            skeleton[j, 1],
            skeleton[j, 2],
            c=color, s=size, alpha=joint_alpha
        )


def plot_sequence_row(
    ax: plt.Axes,
    sequence: np.ndarray,
    num_frames: int = 10,
    masked_joints: Optional[set] = None,
    masked_frames: Optional[set] = None,
    row_label: str = None,
):
    """Plot a sequence of skeleton frames in a row.
    
    Args:
        ax: Matplotlib 3D axes.
        sequence: Skeleton sequence of shape (C, T, V, M) or (T, V, C).
        num_frames: Number of frames to display.
        masked_joints: Set of joint indices that are masked.
        masked_frames: Set of frame indices that are masked.
        row_label: Label for this row.
    """
    # Handle different input shapes
    if len(sequence.shape) == 4:
        # Shape: (C, T, V, M) - take first person
        C, T, V, M = sequence.shape
        sequence = sequence[:, :, :, 0].transpose(1, 2, 0)  # (T, V, C)
    elif len(sequence.shape) == 3:
        if sequence.shape[0] == 3:
            # Shape: (C, T, V)
            sequence = sequence.transpose(1, 2, 0)  # (T, V, C)
    
    T = sequence.shape[0]
    
    # Select evenly spaced frames
    frame_indices = np.linspace(0, T - 1, num_frames, dtype=int)
    
    # Calculate frame spacing
    frame_spacing = 1.5
    
    for i, frame_idx in enumerate(frame_indices):
        frame_masked_joints = masked_joints
        
        # If this frame is masked, show all joints as masked
        if masked_frames and frame_idx in masked_frames:
            frame_masked_joints = set(range(25))
        
        plot_skeleton_frame(
            ax, sequence[frame_idx],
            frame_offset=i * frame_spacing,
            masked_joints=frame_masked_joints,
        )
    
    # Set axis properties
    ax.set_xlim(-1, num_frames * frame_spacing)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    
    # Remove axis labels and ticks for cleaner look
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.set_zlabel('')
    
    # Add row label
    if row_label:
        ax.text2D(-0.15, 0.5, row_label, transform=ax.transAxes, 
                  fontsize=10, verticalalignment='center', fontweight='bold')


@torch.no_grad()
def generate_on_manifold_perturbation(
    vae: ManifoldVAE,
    x: torch.Tensor,
    mask: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Generate on-manifold perturbation using the VAE.
    
    Args:
        vae: Trained ManifoldVAE model.
        x: Original sequence of shape (1, C, T, V, M).
        mask: Boolean mask of shape (1, T, V, M).
        device: Torch device.
    
    Returns:
        Perturbed sequence as numpy array.
    """
    # Apply mask to create x_S
    x_S = apply_mask(x, mask, mask_value=-1.0)
    
    # Generate on-manifold sequence
    x_on_manifold = vae.generate_on_manifold(x_S, mask, num_samples=1)
    
    return x_on_manifold.squeeze(0).cpu().numpy()


def generate_off_manifold_perturbation(
    x: torch.Tensor,
    mask: torch.Tensor,
    baseline: torch.Tensor = None,
) -> np.ndarray:
    """Generate off-manifold (regular SHAP) perturbation.
    
    This replaces masked features with baseline values (zeros or mean).
    
    Args:
        x: Original sequence of shape (1, C, T, V, M).
        mask: Boolean mask of shape (1, T, V, M).
        baseline: Baseline values to use for masked positions. If None, use zeros.
    
    Returns:
        Perturbed sequence as numpy array.
    """
    x_perturbed = x.clone()
    
    # Expand mask to match x dimensions
    mask_expanded = mask.unsqueeze(1).expand_as(x)
    
    if baseline is None:
        # Use zeros as baseline
        x_perturbed[~mask_expanded] = 0.0
    else:
        x_perturbed[~mask_expanded] = baseline.expand_as(x)[~mask_expanded]
    
    return x_perturbed.squeeze(0).cpu().numpy()


def get_perturbation_configs() -> List[Dict]:
    """Get list of perturbation configurations to visualize."""
    return [
        # Body part perturbations (mask out the specified part)
        {
            'name': 'Arms Masked',
            'type': 'spatial',
            'parts': ['left_arm', 'right_arm'],
            'keep': False,
        },
        {
            'name': 'Legs Masked',
            'type': 'spatial',
            'parts': ['left_leg', 'right_leg'],
            'keep': False,
        },
        {
            'name': 'Torso+Head Masked',
            'type': 'spatial',
            'parts': ['torso', 'head'],
            'keep': False,
        },
        # Temporal perturbations
        {
            'name': 'First Half Masked',
            'type': 'temporal',
            'strategy': 'last_half',  # Keep last half = mask first half
        },
        {
            'name': 'Last Half Masked',
            'type': 'temporal',
            'strategy': 'first_half',  # Keep first half = mask last half
        },
        {
            'name': 'Middle Masked',
            'type': 'temporal',
            'strategy': 'edges',  # Custom: keep edges
        },
    ]


def create_mask_for_config(
    config: Dict,
    batch_size: int,
    temporal_frames: int,
    num_joints: int,
    num_persons: int,
    device: torch.device,
) -> Tuple[torch.Tensor, set, set]:
    """Create mask tensor and get masked joints/frames for a perturbation config.
    
    Returns:
        Tuple of (mask tensor, masked_joints set, masked_frames set)
    """
    masked_joints = set()
    masked_frames = set()
    
    if config['type'] == 'spatial':
        mask = spatial_mask(
            batch_size, temporal_frames, num_joints, num_persons,
            body_parts=config['parts'],
            keep=config.get('keep', False),
            device=device,
        )
        # Get masked joints
        for part in config['parts']:
            if not config.get('keep', False):
                masked_joints.update(get_body_part_joints(part))
    
    elif config['type'] == 'temporal':
        strategy = config['strategy']
        
        if strategy == 'edges':
            # Custom: keep first and last quarter, mask middle
            keep_frames = list(range(temporal_frames // 4)) + \
                         list(range(3 * temporal_frames // 4, temporal_frames))
            mask = torch.zeros(batch_size, temporal_frames, num_joints, num_persons,
                             dtype=torch.bool, device=device)
            for f in keep_frames:
                mask[:, f, :, :] = True
            masked_frames = set(range(temporal_frames // 4, 3 * temporal_frames // 4))
        else:
            mask = temporal_mask(
                batch_size, temporal_frames, num_joints, num_persons,
                strategy=strategy,
                device=device,
            )
            # Determine masked frames
            if strategy == 'first_half':
                masked_frames = set(range(temporal_frames // 2, temporal_frames))
            elif strategy == 'last_half':
                masked_frames = set(range(temporal_frames // 2))
    
    return mask, masked_joints, masked_frames


def visualize_perturbations(
    vae: ManifoldVAE,
    sequence: np.ndarray,
    perturbation_configs: List[Dict],
    device: torch.device,
    output_path: Path,
    sample_idx: int = 0,
    num_frames: int = 10,
):
    """Create visualization comparing original, on-manifold, and off-manifold perturbations.
    
    Args:
        vae: Trained ManifoldVAE model.
        sequence: Original skeleton sequence of shape (C, T, V, M).
        perturbation_configs: List of perturbation configurations (3 items).
        device: Torch device.
        output_path: Path to save the figure.
        sample_idx: Sample index for labeling.
        num_frames: Number of frames to display per row.
    """
    # Use only first 3 perturbation configs
    configs = perturbation_configs[:3]
    
    # Create figure with 7 rows
    fig = plt.figure(figsize=(20, 28))
    
    # Get sequence info
    C, T, V, M = sequence.shape
    
    # Convert to tensor
    x = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Row labels
    row_labels = [
        'Original',
        f'On-manifold:\n{configs[0]["name"]}',
        f'On-manifold:\n{configs[1]["name"]}',
        f'On-manifold:\n{configs[2]["name"]}',
        f'Off-manifold:\n{configs[0]["name"]}',
        f'Off-manifold:\n{configs[1]["name"]}',
        f'Off-manifold:\n{configs[2]["name"]}',
    ]
    
    sequences_to_plot = [sequence]  # Original
    masked_joints_list = [None]
    masked_frames_list = [None]
    
    # Generate on-manifold perturbations
    print("Generating on-manifold perturbations...")
    for config in configs:
        mask, masked_joints, masked_frames = create_mask_for_config(
            config, 1, T, V, M, device
        )
        perturbed = generate_on_manifold_perturbation(vae, x, mask, device)
        sequences_to_plot.append(perturbed)
        masked_joints_list.append(masked_joints if config['type'] == 'spatial' else None)
        masked_frames_list.append(masked_frames if config['type'] == 'temporal' else None)
    
    # Generate off-manifold perturbations
    print("Generating off-manifold perturbations...")
    for config in configs:
        mask, masked_joints, masked_frames = create_mask_for_config(
            config, 1, T, V, M, device
        )
        perturbed = generate_off_manifold_perturbation(x, mask)
        sequences_to_plot.append(perturbed)
        masked_joints_list.append(masked_joints if config['type'] == 'spatial' else None)
        masked_frames_list.append(masked_frames if config['type'] == 'temporal' else None)
    
    # Plot each row
    for row_idx, (seq, masked_joints, masked_frames, label) in enumerate(
        zip(sequences_to_plot, masked_joints_list, masked_frames_list, row_labels)
    ):
        ax = fig.add_subplot(7, 1, row_idx + 1, projection='3d')
        plot_sequence_row(
            ax, seq, num_frames=num_frames,
            masked_joints=masked_joints,
            masked_frames=masked_frames,
            row_label=label,
        )
        
        # Set viewing angle
        ax.view_init(elev=15, azim=-70)
    
    # Add title
    fig.suptitle(
        f'Skeleton Perturbation Comparison (Sample {sample_idx})\n'
        'On-manifold: VAE-generated realistic perturbations | '
        'Off-manifold: Direct feature masking (zeros)',
        fontsize=14, fontweight='bold', y=0.98
    )
    
    plt.tight_layout(rect=[0.05, 0, 1, 0.96])
    
    # Save figure
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved: {output_path}")


def visualize_single_comparison(
    vae: ManifoldVAE,
    sequence: np.ndarray,
    perturbation_name: str,
    mask: torch.Tensor,
    masked_joints: set,
    masked_frames: set,
    device: torch.device,
    output_path: Path,
    sample_idx: int = 0,
    num_frames: int = 10,
):
    """Create a single comparison plot for one perturbation type.
    
    Shows 3 rows: Original, On-manifold, Off-manifold.
    """
    fig = plt.figure(figsize=(20, 12))
    
    C, T, V, M = sequence.shape
    x = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Generate perturbations
    on_manifold = generate_on_manifold_perturbation(vae, x, mask, device)
    off_manifold = generate_off_manifold_perturbation(x, mask)
    
    sequences = [sequence, on_manifold, off_manifold]
    labels = ['Original', f'On-manifold: {perturbation_name}', f'Off-manifold: {perturbation_name}']
    
    for row_idx, (seq, label) in enumerate(zip(sequences, labels)):
        ax = fig.add_subplot(3, 1, row_idx + 1, projection='3d')
        
        # Only show masking visual on perturbed rows
        mj = masked_joints if row_idx > 0 else None
        mf = masked_frames if row_idx > 0 else None
        
        plot_sequence_row(ax, seq, num_frames=num_frames,
                         masked_joints=mj, masked_frames=mf, row_label=label)
        ax.view_init(elev=15, azim=-70)
    
    fig.suptitle(f'Perturbation: {perturbation_name} (Sample {sample_idx})',
                fontsize=14, fontweight='bold')
    
    plt.tight_layout(rect=[0.05, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize on-manifold vs off-manifold SHAP perturbations'
    )
    parser.add_argument('--vae-checkpoint', type=str, required=True,
                       help='Path to VAE checkpoint')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--sample-idx', type=int, default=0,
                       help='Sample index to visualize')
    parser.add_argument('--output', type=str, default='./visualizations',
                       help='Output directory')
    parser.add_argument('--device', type=int, default=0,
                       help='GPU device ID')
    parser.add_argument('--num-frames', type=int, default=10,
                       help='Number of frames to display per row')
    parser.add_argument('--individual', action='store_true',
                       help='Create individual plots for each perturbation')
    args = parser.parse_args()
    
    # Setup
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load config and model
    config = load_config(args.config)
    print('Loading VAE model...')
    vae = load_vae(args.vae_checkpoint, config, device)
    
    # Load data
    print('Loading data...')
    dataset = Feeder(
        data_path=config['data']['path'],
        split='test',
        window_size=config['data']['window_size'],
        random_rot=False,
    )
    
    data, label, _ = dataset[args.sample_idx]
    print(f'Sample {args.sample_idx}: Label {label}, Shape {data.shape}')
    
    # Get perturbation configs
    perturbation_configs = get_perturbation_configs()
    
    # Create combined visualization
    print('\nCreating combined visualization...')
    visualize_perturbations(
        vae, data, perturbation_configs, device,
        output_dir / f'perturbation_comparison_sample{args.sample_idx}.png',
        sample_idx=args.sample_idx,
        num_frames=args.num_frames,
    )
    
    # Create individual visualizations if requested
    if args.individual:
        print('\nCreating individual visualizations...')
        C, T, V, M = data.shape
        x = torch.tensor(data, dtype=torch.float32).unsqueeze(0).to(device)
        
        for i, pconfig in enumerate(perturbation_configs):
            mask, masked_joints, masked_frames = create_mask_for_config(
                pconfig, 1, T, V, M, device
            )
            
            visualize_single_comparison(
                vae, data, pconfig['name'], mask, masked_joints, masked_frames,
                device,
                output_dir / f'perturbation_{i}_{pconfig["name"].replace(" ", "_").lower()}_sample{args.sample_idx}.png',
                sample_idx=args.sample_idx,
                num_frames=args.num_frames,
            )
    
    print('\nVisualization complete!')


if __name__ == '__main__':
    main()
