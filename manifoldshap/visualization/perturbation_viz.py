#!/usr/bin/env python3
"""Reusable visualization utilities for manifold perturbations.

This module provides modular functions for generating perturbation visualizations
that can be used in both training scripts and standalone visualization scripts.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib import gridspec

from manifoldshap.perturbations.coalition import spatial_mask, temporal_mask, apply_mask
from manifoldshap.visualization.skeleton_viz import (
    reshape_pose,
    plot_skeleton_frame,
    H36M_BONE_CONNECTIONS,
    CMU_BONE_CONNECTIONS,
)


def generate_reconstruction(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Generate reconstruction of a sequence (no masking).
    
    Args:
        model: Lie VAE model with posterior_net and decoder
        x: Input sequence (T, D)
        y: Action label (scalar tensor)
        device: Device
    
    Returns:
        Reconstructed sequence (T, D)
    """
    T, D = x.shape
    
    # Create batch
    x_batch = x.unsqueeze(0).to(device)  # (1, T, D)
    y_batch = y.unsqueeze(0).to(device) if y.dim() == 0 else y.to(device)
    
    # Create one-hot action encoding
    num_actions = model.num_actions
    y_onehot = F.one_hot(y_batch.long(), num_classes=num_actions).float()
    
    # Initialize hidden states
    model.init_hidden(num_samples=1)
    
    # Generate sequence
    x_recon = []
    prior_vec = torch.zeros((1, D), device=device)
    
    with torch.no_grad():
        for t in range(T):
            # Build condition vector
            condition_vec = y_onehot
            if model.time_counter:
                time_counter = t / (T - 1) if T > 1 else 0.0
                time_counter_vec = torch.full((1, 1), time_counter, device=device)
                condition_vec = torch.cat([y_onehot, time_counter_vec], dim=1)
            
            # Encode with posterior (using actual input)
            h_post = torch.cat([x_batch[:, t], condition_vec], dim=1)
            z_post, mu_post, logvar_post, _ = model.posterior_net(h_post)
            
            # Sample z (can just use the sampled z from posterior)
            z_t = z_post
            
            # Decode
            h_prior = torch.cat([prior_vec, condition_vec], dim=1)
            h_decoder = torch.cat([h_prior, z_t], dim=1)
            x_pred, _ = model.decoder(h_decoder)
            
            x_recon.append(x_pred)
            
            # Use teacher-forced mode: ground truth as prior for next timestep
            # This prevents error accumulation and shows true VAE reconstruction quality (12.76mm)
            if t < T - 1:
                prior_vec = x_batch[:, t]  # Use ground truth (teacher-forced)
            # Note: For last frame, prior_vec doesn't matter as loop ends
    
    x_recon = torch.cat(x_recon, dim=0)  # (T, D)
    
    return x_recon.cpu()


def generate_manifold_perturbation(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate on-manifold perturbation using masked encoder.
    
    Args:
        model: Lie VAE model with masked_encoder and decoder
        x: Input sequence (T, D)
        y: Action label (scalar tensor)
        mask: Coalition mask (1, T, V, 1)
        device: Device
    
    Returns:
        Tuple of (perturbed_sequence, masked_input), both (T, D)
    """
    T, D = x.shape
    num_joints = D // 3
    
    # Create batch
    x_batch = x.unsqueeze(0).to(device)  # (1, T, D)
    y_batch = y.unsqueeze(0).to(device) if y.dim() == 0 else y.to(device)
    
    # Create one-hot action encoding
    num_actions = model.num_actions
    y_onehot = F.one_hot(y_batch.long(), num_classes=num_actions).float()
    
    # Apply mask to input
    x_reshaped = x_batch.view(1, T, num_joints, 3).permute(0, 3, 1, 2).unsqueeze(-1)  # (1, 3, T, V, 1)
    x_masked = apply_mask(x_reshaped, mask, mask_value=-1.0)
    x_masked_flat = x_masked.permute(0, 2, 3, 1, 4).reshape(1, T, D)  # (1, T, D)
    
    # Initialize hidden states
    model.init_hidden(num_samples=1)
    
    # Generate sequence
    x_recon = []
    prior_vec = torch.zeros((1, D), device=device)
    
    with torch.no_grad():
        for t in range(T):
            # Build condition vector
            condition_vec = y_onehot
            if model.time_counter:
                time_counter = t / (T - 1) if T > 1 else 0.0
                time_counter_vec = torch.full((1, 1), time_counter, device=device)
                condition_vec = torch.cat([y_onehot, time_counter_vec], dim=1)
            
            # Sample from masked encoder
            h_masked = torch.cat([x_masked_flat[:, t], condition_vec], dim=1)
            weights_r, mus_r, logvars_r = model.masked_encoder(h_masked)
            
            # Sample z from mixture (pick component with highest weight)
            max_idx = weights_r.argmax(dim=1).item()
            mu_selected = mus_r[0, max_idx].unsqueeze(0)  # (1, D)
            logvar_selected = logvars_r[0, max_idx].unsqueeze(0)  # (1, D)
            
            # Reparameterization
            std = torch.exp(0.5 * logvar_selected)
            eps = torch.randn_like(std)
            z_t = mu_selected + eps * std  # (1, D)
            
            # Decode
            h_prior = torch.cat([prior_vec, condition_vec], dim=1)
            h_decoder = torch.cat([h_prior, z_t], dim=1)
            x_pred, _ = model.decoder(h_decoder)
            
            x_recon.append(x_pred)
            
            # Use teacher-forced mode: ground truth as prior for next timestep
            # This prevents error accumulation and shows clean perturbation effect (not contaminated by drift)
            if t < T - 1:
                prior_vec = x_batch[:, t]  # Use ground truth (teacher-forced)
            # Note: For last frame, prior_vec doesn't matter as loop ends
    
    x_recon = torch.cat(x_recon, dim=0)  # (T, D)
    
    return x_recon.cpu(), x_masked_flat.squeeze(0).cpu()  # (T, D), (T, D)


def create_perturbation_mask(
    pert_name: str,
    T: int,
    num_joints: int,
    num_persons: int,
    dataset_type: str,
    device: torch.device,
) -> torch.Tensor:
    """Create a perturbation mask based on the perturbation type.
    
    Args:
        pert_name: Name of perturbation (e.g., 'right_arm', 'first_half')
        T: Number of temporal frames
        num_joints: Number of joints
        num_persons: Number of persons
        dataset_type: Dataset type ('h36m', '3dpw', 'cmu', 'ntu25', 'ntu120')
        device: Device
    
    Returns:
        Mask tensor (1, T, V, 1) where 1=keep, 0=mask
    """
    # Spatial perturbations
    spatial_parts = ['left_arm', 'right_arm', 'left_leg', 'right_leg',
                     'upper_body', 'lower_body', 'head', 'spine', 'arms', 'legs']
    
    if pert_name in spatial_parts:
        # keep=False means we MASK these body parts (set to -1), keeping everything else
        mask = spatial_mask(
            batch_size=1,
            temporal_frames=T,
            num_joints=num_joints,
            num_persons=num_persons,
            body_parts=[pert_name],
            keep=False,  # MASK the specified body parts
            dataset=dataset_type,
            device=device,
        )
    # Temporal perturbations
    elif pert_name in ['first_half', 'last_half', 'second_half']:
        if pert_name == 'second_half':
            pert_name = 'last_half'  # Alias
        
        mask = temporal_mask(
            batch_size=1,
            temporal_frames=T,
            num_joints=num_joints,
            num_persons=num_persons,
            strategy=pert_name,
            keep_ratio=0.5,
            device=device,
        )
    elif pert_name in ['first_third', 'middle_third', 'last_third']:
        # Map thirds to strategies
        if pert_name == 'first_third':
            strategy = 'first_n'
        elif pert_name == 'middle_third':
            strategy = 'middle'
        else:  # last_third
            strategy = 'last_n'
        
        mask = temporal_mask(
            batch_size=1,
            temporal_frames=T,
            num_joints=num_joints,
            num_persons=num_persons,
            strategy=strategy,
            keep_ratio=0.33,
            device=device,
        )
    else:
        raise ValueError(f"Unknown perturbation type: {pert_name}")
    
    return mask


def visualize_perturbations(
    model,
    x: torch.Tensor,
    y: int,
    perturbations: List[str],
    output_path: Path,
    dataset_type: str,
    device: torch.device,
    show_masked_input: bool = False,
    num_frames: int = 10,
) -> None:
    """Create multi-row visualization of perturbations.
    
    Creates a figure with:
    - Row 1: Original (black) + Reconstruction (red) overlaid
    - Rows 2-N: Each perturbation (blue) overlaid on original (pale gray)
    
    Args:
        model: Lie VAE model
        x: Input sequence (T, D)
        y: Action label
        perturbations: List of perturbation names
        output_path: Output file path
        dataset_type: Dataset type ('h36m', '3dpw', 'cmu', 'ntu25', 'ntu120')
        device: Device
        show_masked_input: Whether to show purple masked input skeleton for debugging
        num_frames: Number of frames to visualize
    """
    T, D = x.shape
    num_joints = D // 3
    
    # Generate perturbations
    perturbation_data = []
    
    for pert_name in perturbations:
        try:
            # Create mask
            mask = create_perturbation_mask(
                pert_name, T, num_joints, num_persons=1,
                dataset_type=dataset_type, device=device
            )
            
            # Generate perturbation
            x_perturbed, x_masked_input = generate_manifold_perturbation(
                model, x, torch.tensor(y), mask, device
            )
            perturbation_data.append({
                'name': pert_name,
                'sequence': x_perturbed,
                'masked_input': x_masked_input,
                'mask': mask,
            })
        except Exception as e:
            print(f"Warning: Failed to generate perturbation '{pert_name}': {e}")
            continue
    
    if not perturbation_data:
        print("Warning: No perturbations generated")
        return
    
    # Generate reconstruction of original (no masking)
    x_recon = generate_reconstruction(model, x, torch.tensor(y), device)
    
    # Create visualization
    num_rows = len(perturbation_data) + 1  # +1 for original
    num_frames_viz = min(T, num_frames)  # Show at most num_frames frames
    frame_indices = np.linspace(0, T-1, num_frames_viz, dtype=int)
    
    # Optimized figure size
    fig = plt.figure(figsize=(num_frames_viz * 2.0, num_rows * 2.5))
    gs = gridspec.GridSpec(num_rows, num_frames_viz, hspace=-0.15, wspace=-0.3,
                          left=0.005, right=0.995, top=0.99, bottom=0.01)
    
    # Reshape sequences for visualization
    x_viz = x.reshape(T, num_joints, 3).numpy()  # (T, V, 3)
    x_recon_viz = x_recon.reshape(T, num_joints, 3).numpy()  # (T, V, 3)
    
    # Compute global axis limits for equal aspect ratio
    all_joints = x_viz[frame_indices].reshape(-1, 3)
    x_range = [all_joints[:, 0].min(), all_joints[:, 0].max()]
    y_range = [all_joints[:, 1].min(), all_joints[:, 1].max()]
    z_range = [all_joints[:, 2].min(), all_joints[:, 2].max()]
    
    max_range = max(
        x_range[1] - x_range[0],
        y_range[1] - y_range[0],
        z_range[1] - z_range[0]
    ) / 2.0
    
    mid_x = (x_range[0] + x_range[1]) / 2.0
    mid_y = (y_range[0] + y_range[1]) / 2.0
    mid_z = (z_range[0] + z_range[1]) / 2.0
    
    # Row 1: Original (black) + Reconstruction (red)
    for col, frame_idx in enumerate(frame_indices):
        ax = fig.add_subplot(gs[0, col], projection='3d')
        
        # Plot original in black
        plot_skeleton_frame(
            x_viz[frame_idx], ax, dataset_type=dataset_type,
            color_joints='black', color_bones='black',
        )
        
        # Plot reconstruction in red (overlaid)
        joints_3d = x_recon_viz[frame_idx]
        plot_x = joints_3d[:, 0]
        plot_y = joints_3d[:, 2]
        plot_z = joints_3d[:, 1]
        
        # Get bone connections
        if dataset_type == 'h36m':
            bone_connections = H36M_BONE_CONNECTIONS
        elif dataset_type == 'cmu':
            bone_connections = CMU_BONE_CONNECTIONS
        else:
            bone_connections = H36M_BONE_CONNECTIONS
        
        # Plot reconstruction bones
        for i, j in bone_connections:
            xs = [plot_x[i], plot_x[j]]
            ys = [plot_y[i], plot_y[j]]
            zs = [plot_z[i], plot_z[j]]
            ax.plot(xs, ys, zs, color='red', linewidth=2, alpha=0.7)
        
        # Plot reconstruction joints
        ax.scatter(
            plot_x, plot_y, plot_z,
            c='red', s=20, alpha=0.9,
            edgecolors='black', linewidths=0.5,
        )
        
        # Set equal aspect ratio and remove axes
        ax.set_xlim([mid_x - max_range, mid_x + max_range])
        ax.set_ylim([mid_y - max_range, mid_y + max_range])
        ax.set_zlim([mid_z - max_range, mid_z + max_range])
        ax.set_axis_off()
        ax.patch.set_alpha(0.0)
        
        if col == 0:
            ax.text2D(0.02, 0.98, 'Original (black) + Reconstruction (red)',
                     transform=ax.transAxes, fontsize=14,
                     verticalalignment='top', fontweight='bold')
    
    # Rows 2-N: Perturbations
    for row_idx, pert in enumerate(perturbation_data, start=1):
        x_pert_viz = pert['sequence'].reshape(T, num_joints, 3).numpy()
        x_masked_viz = pert['masked_input'].reshape(T, num_joints, 3).numpy()
        mask = pert['mask']  # (1, T, V, 1)
        
        # Determine which joints were UNMASKED (kept as input)
        mask_per_joint = mask.squeeze().cpu().numpy()  # (T, V)
        
        for col, frame_idx in enumerate(frame_indices):
            ax = fig.add_subplot(gs[row_idx, col], projection='3d')
            
            # Get mask for this frame
            joint_mask = mask_per_joint[frame_idx]  # (V,)
            
            # Plot original in pale gray (background)
            plot_skeleton_frame(
                x_viz[frame_idx], ax, dataset_type=dataset_type,
                color_joints='lightgray', color_bones='lightgray',
            )
            
            # Plot perturbed output in blue
            plot_skeleton_frame(
                x_pert_viz[frame_idx], ax, dataset_type=dataset_type,
                color_joints='blue', color_bones='blue',
            )
            
            # Overlay pink markers for unmasked joints (joints that were used as input)
            # These should ALWAYS be shown to indicate which joints the model had access to
            unmasked_indices = np.where(joint_mask == 1)[0]
            if len(unmasked_indices) > 0:
                joints_3d = x_viz[frame_idx]
                plot_x = joints_3d[unmasked_indices, 0]
                plot_y = joints_3d[unmasked_indices, 2]
                plot_z = joints_3d[unmasked_indices, 1]
                
                ax.scatter(
                    plot_x, plot_y, plot_z,
                    c='hotpink', s=30, alpha=0.9,
                    edgecolors='black', linewidths=0.5, marker='o',
                )
            
            # Set equal aspect ratio and remove axes
            ax.set_xlim([mid_x - max_range, mid_x + max_range])
            ax.set_ylim([mid_y - max_range, mid_y + max_range])
            ax.set_zlim([mid_z - max_range, mid_z + max_range])
            ax.set_axis_off()
            ax.patch.set_alpha(0.0)
            
            if col == 0:
                label = pert['name'].replace('_', ' ').title()
                ax.text2D(0.02, 0.98, label, transform=ax.transAxes,
                         fontsize=14, verticalalignment='top', fontweight='bold')
    
    plt.suptitle(f'Manifold Perturbations - Action {y}', fontsize=14, y=0.995)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}")
