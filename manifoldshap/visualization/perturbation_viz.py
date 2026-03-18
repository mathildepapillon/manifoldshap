#!/usr/bin/env python3
"""Reusable visualization utilities for manifold perturbations.

This module provides modular functions for generating perturbation visualizations
that can be used in both training scripts and standalone visualization scripts.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib import gridspec

from manifoldshap.perturbations.body_parts import get_body_part_joints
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
            
            # Autoregressive: same as eval_checkpoint.py evaluate_mpjpe_autoregressive (prior_vec = x_pred)
            if t < T - 1:
                prior_vec = x_pred
            # Note: For last frame, prior_vec doesn't matter as loop ends
    
    x_recon = torch.cat(x_recon, dim=0)  # (T, D)
    
    return x_recon.cpu()


def generate_manifold_perturbation(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    device: torch.device,
    use_gt_for_unmasked: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate on-manifold perturbation using masked encoder.

    Args:
        model: Lie VAE model with masked_encoder and decoder
        x: Input sequence (T, D)
        y: Action label (scalar tensor)
        mask: Coalition mask (1, T, V, 1) — 1=keep (unmasked), 0=absent (masked)
        device: Device
        use_gt_for_unmasked: If True, use the hybrid teacher-forced approach:
            - prior_vec for unmasked joints = exact ground-truth x[t-1]  (no drift)
            - prior_vec for masked joints   = previous decoder output    (temporal continuity)
            - output for unmasked joints    = exact ground-truth x[t]    (zero reconstruction noise)
            - output for masked joints      = decoder output              (VAE-generated perturbation)
            If False (default), fully autoregressive: prior_vec = x_pred each step,
            output = full decoder prediction (original behaviour).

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
    x_masked = apply_mask(x_reshaped, mask.to(device), mask_value=-1.0)
    x_masked_flat = x_masked.permute(0, 2, 3, 1, 4).reshape(1, T, D)  # (1, T, D)

    # Initialize hidden states
    model.init_hidden(num_samples=1)

    x_recon = []
    prior_vec = torch.zeros((1, D), device=device)
    pred_masked = torch.zeros((1, D), device=device)  # tracks last decoder output for masked joints

    # Sample GMM component index once for the whole sequence so the perturbation stays in
    # one mode of the mixture across all frames (avoids inter-frame component switches that
    # cause jitter). Each frame still reparameterises independently within that component.
    comp_seq = None  # set on the first encoder call, then reused

    with torch.no_grad():
        for t in range(T):
            # Build condition vector
            condition_vec = y_onehot
            time_frac = t / (T - 1) if T > 1 else 0.0
            if model.time_counter:
                time_counter_vec = torch.full((1, 1), time_frac, device=device)
                condition_vec = torch.cat([y_onehot, time_counter_vec], dim=1)

            # Encode masked frame; sample component once then reuse across all timesteps
            h_masked = torch.cat([x_masked_flat[:, t], condition_vec], dim=1)
            weights_r, mus_r, logvars_r = model.masked_encoder(h_masked, time_frac=time_frac)
            if comp_seq is None:
                comp_seq = torch.multinomial(weights_r, 1).squeeze(1)  # (1,) — fixed for sequence
            z_mu = mus_r[torch.arange(1, device=device), comp_seq]     # (1, latent_dim)
            z_lv = logvars_r[torch.arange(1, device=device), comp_seq] # (1, latent_dim)
            z_t  = z_mu + torch.exp(0.5 * z_lv) * torch.randn_like(z_mu)

            if use_gt_for_unmasked:
                # Hybrid prior_vec:
                #   unmasked joints → exact GT from previous frame (teacher forced, zero drift)
                #   masked joints   → previous decoder output (autoregressive, temporal continuity)
                # mask[:, t, :, 0] shape (1, V): True = unmasked (kept), False = masked (absent)
                joint_mask_t = mask[0, t, :, 0].to(device)          # (V,) bool
                coord_mask_t = joint_mask_t.repeat_interleave(3)     # (D,) bool
                if t == 0:
                    hybrid_prior = torch.zeros((1, D), device=device)
                else:
                    hybrid_prior = x_batch[:, t - 1].clone()                    # GT for all
                    hybrid_prior[:, ~coord_mask_t] = pred_masked[:, ~coord_mask_t]  # predicted for masked

                h_prior = torch.cat([hybrid_prior, condition_vec], dim=1)
                h_decoder = torch.cat([h_prior, z_t], dim=1)
                x_pred, _ = model.decoder(h_decoder)

                pred_masked = x_pred.clone()   # save full prediction for next-step masked joints

                # Hybrid output: GT for unmasked, VAE for masked
                x_output = x_batch[:, t].clone()
                x_output[:, ~coord_mask_t] = x_pred[:, ~coord_mask_t]
                x_recon.append(x_output)
            else:
                # Original fully-autoregressive behaviour
                h_prior = torch.cat([prior_vec, condition_vec], dim=1)
                h_decoder = torch.cat([h_prior, z_t], dim=1)
                x_pred, _ = model.decoder(h_decoder)
                x_recon.append(x_pred)
                if t < T - 1:
                    prior_vec = x_pred

    x_recon = torch.cat(x_recon, dim=0)  # (T, D)
    return x_recon.cpu(), x_masked_flat.squeeze(0).cpu()  # (T, D), (T, D)


def generate_manifold_perturbation_batched(
    model,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    mask_batch: torch.Tensor,
    device: torch.device,
    use_gt_for_unmasked: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate on-manifold perturbation for a batch of sequences (masked encoder + decoder).

    Args:
        model: Lie VAE model with masked_encoder and decoder
        x_batch: Input sequences (B, T, D)
        y_batch: Action labels (B,) or (B, 1)
        mask_batch: Coalition mask (B, T, V, 1) — 1=keep, 0=absent
        device: Device
        use_gt_for_unmasked: If True, use the hybrid teacher-forced approach (see
            generate_manifold_perturbation for full description). Default False
            preserves original fully-autoregressive behaviour.

    Returns:
        Tuple of (perturbed_sequences (B, T, D), masked_inputs (B, T, D))
    """
    B, T, D = x_batch.shape
    num_joints = D // 3

    x_batch = x_batch.to(device)
    y_batch = y_batch.to(device)
    if y_batch.dim() == 1:
        y_batch = y_batch.unsqueeze(-1)
    mask_batch = mask_batch.to(device)

    num_actions = model.num_actions
    y_onehot = F.one_hot(y_batch.long().squeeze(-1), num_classes=num_actions).float()

    # Apply mask: (B, T, D) -> (B, 3, T, V, 1)
    x_reshaped = x_batch.view(B, T, num_joints, 3).permute(0, 3, 1, 2).unsqueeze(-1)
    x_masked = apply_mask(x_reshaped, mask_batch, mask_value=-1.0)
    x_masked_flat = x_masked.permute(0, 2, 3, 1, 4).reshape(B, T, D)

    model.init_hidden(num_samples=B)

    x_recon = []
    prior_vec = torch.zeros((B, D), device=device)
    pred_masked = torch.zeros((B, D), device=device)  # tracks last decoder output for masked joints

    # Sample GMM component index once per sequence-in-batch so each sample stays in one
    # mixture mode across all frames, preventing inter-frame component switches.
    comp_seq = None  # set on the first encoder call, then reused

    with torch.no_grad():
        for t in range(T):
            condition_vec = y_onehot
            time_frac = t / (T - 1) if T > 1 else 0.0
            if model.time_counter:
                time_counter_vec = torch.full((B, 1), time_frac, device=device)
                condition_vec = torch.cat([y_onehot, time_counter_vec], dim=1)

            h_masked = torch.cat([x_masked_flat[:, t], condition_vec], dim=1)
            weights_r, mus_r, logvars_r = model.masked_encoder(h_masked, time_frac=time_frac)

            # Per-sample multinomial sample (once) then reparameterise each frame
            if comp_seq is None:
                comp_seq = torch.multinomial(weights_r, 1).squeeze(1)          # (B,) — fixed for sequence
            z_mu  = mus_r[torch.arange(B, device=device), comp_seq]            # (B, latent_dim)
            z_lv  = logvars_r[torch.arange(B, device=device), comp_seq]        # (B, latent_dim)
            z_t   = z_mu + torch.exp(0.5 * z_lv) * torch.randn_like(z_mu)

            if use_gt_for_unmasked:
                # Vectorised hybrid prior_vec:
                #   mask_batch[:, t, :, 0] shape (B, V): True = unmasked, False = masked
                coord_mask_t = mask_batch[:, t, :, 0].repeat_interleave(3, dim=1)  # (B, D) bool
                if t == 0:
                    hybrid_prior = torch.zeros((B, D), device=device)
                else:
                    hybrid_prior = x_batch[:, t - 1].clone()                       # GT for all
                    hybrid_prior[~coord_mask_t] = pred_masked[~coord_mask_t]        # predicted for masked

                h_prior = torch.cat([hybrid_prior, condition_vec], dim=1)
                h_decoder = torch.cat([h_prior, z_t], dim=1)
                x_pred, _ = model.decoder(h_decoder)

                pred_masked = x_pred.clone()

                # Hybrid output: GT for unmasked, VAE for masked
                x_output = x_batch[:, t].clone()
                x_output[~coord_mask_t] = x_pred[~coord_mask_t]
                x_recon.append(x_output)
            else:
                h_prior = torch.cat([prior_vec, condition_vec], dim=1)
                h_decoder = torch.cat([h_prior, z_t], dim=1)
                x_pred, _ = model.decoder(h_decoder)
                x_recon.append(x_pred)
                if t < T - 1:
                    prior_vec = x_pred

    x_recon = torch.stack(x_recon, dim=1)
    return x_recon.cpu(), x_masked_flat.cpu()


def create_perturbation_mask(
    pert_name: str,
    T: int,
    num_joints: int,
    num_persons: int,
    dataset_type: str,
    device: torch.device,
    batch_size: int = 1,
) -> torch.Tensor:
    """Create a perturbation mask based on the perturbation type.
    
    Args:
        pert_name: Name of perturbation (e.g., 'right_arm', 'first_half')
        T: Number of temporal frames
        num_joints: Number of joints
        num_persons: Number of persons
        dataset_type: Dataset type ('h36m', '3dpw', 'cmu', 'ntu25', 'ntu120')
        device: Device
        batch_size: If > 1, returns mask (batch_size, T, V, 1); otherwise (1, T, V, 1).
    
    Returns:
        Mask tensor (batch_size, T, V, 1) or (1, T, V, 1) where 1=keep, 0=mask
    """
    # Spatial perturbations — dynamic lookup via body_parts.py.
    # Any name known to get_body_part_joints() is accepted without an explicit whitelist.
    try:
        get_body_part_joints(pert_name, dataset=dataset_type)  # raises ValueError if unknown
        mask = spatial_mask(
            batch_size=batch_size,
            temporal_frames=T,
            num_joints=num_joints,
            num_persons=num_persons,
            body_parts=[pert_name],
            keep=False,  # MASK the specified body parts, keep everything else
            dataset=dataset_type,
            device=device,
        )
    except ValueError:
        # Not a body-part name — try temporal strategies
        if pert_name in ['first_half', 'last_half', 'second_half']:
            if pert_name == 'second_half':
                pert_name = 'last_half'  # alias

            mask = temporal_mask(
                batch_size=batch_size,
                temporal_frames=T,
                num_joints=num_joints,
                num_persons=num_persons,
                strategy=pert_name,
                keep_ratio=0.5,
                device=device,
            )
        elif pert_name in ['first_third', 'middle_third', 'last_third']:
            if pert_name == 'first_third':
                strategy = 'first_n'
            elif pert_name == 'middle_third':
                strategy = 'middle'
            else:
                strategy = 'last_n'

            mask = temporal_mask(
                batch_size=batch_size,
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
    use_gt_for_unmasked: bool = False,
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
                model, x, torch.tensor(y), mask, device,
                use_gt_for_unmasked=use_gt_for_unmasked,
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


def visualize_perturbations_multi_action(
    model,
    sequences: List[Tuple[torch.Tensor, int]],
    perturbations: List[str],
    output_path: Path,
    dataset_type: str,
    device: torch.device,
    show_masked_input: bool = False,
    num_frames: int = 10,
    action_labels: Optional[List[str]] = None,
    use_gt_for_unmasked: bool = False,
) -> None:
    """Create one figure with multiple action blocks stacked vertically.

    Each block is (1 + len(perturbations)) rows x num_frames columns, same layout
    as visualize_perturbations. Axis limits are computed per block.

    Args:
        model: Lie VAE model
        sequences: List of (x, y) with x (T, D), y action id
        perturbations: List of perturbation names
        output_path: Output file path
        dataset_type: Dataset type ('h36m', '3dpw', 'cmu', 'ntu25', 'ntu120')
        device: Device
        show_masked_input: Whether to show masked input (currently unused, for API parity)
        num_frames: Number of frames per sequence
        action_labels: Optional list of display labels per action (same length as sequences)
    """
    if not sequences:
        print("Warning: No sequences provided for multi-action visualization")
        return

    num_actions = len(sequences)
    T, D = sequences[0][0].shape
    num_joints = D // 3

    # Build perturbation data and reconstruction for each sequence
    block_data = []
    for x, y in sequences:
        x = x.cpu()
        y_val = y if isinstance(y, int) else y.item()
        perturbation_data = []
        for pert_name in perturbations:
            try:
                mask = create_perturbation_mask(
                    pert_name, T, num_joints, num_persons=1,
                    dataset_type=dataset_type, device=device
                )
                x_perturbed, x_masked_input = generate_manifold_perturbation(
                    model, x, torch.tensor(y_val), mask, device,
                    use_gt_for_unmasked=use_gt_for_unmasked,
                )
                perturbation_data.append({
                    'name': pert_name,
                    'sequence': x_perturbed,
                    'masked_input': x_masked_input,
                    'mask': mask,
                })
            except Exception as e:
                print(f"Warning: Failed to generate perturbation '{pert_name}' for action {y_val}: {e}")
                continue
        if not perturbation_data:
            continue
        x_recon = generate_reconstruction(model, x, torch.tensor(y_val), device)
        block_data.append({
            'x': x,
            'y': y_val,
            'x_recon': x_recon,
            'perturbation_data': perturbation_data,
        })

    if not block_data:
        print("Warning: No block data generated for multi-action visualization")
        return

    num_frames_viz = min(T, num_frames)
    frame_indices = np.linspace(0, T - 1, num_frames_viz, dtype=int)
    total_rows = sum(1 + len(b['perturbation_data']) for b in block_data)

    fig = plt.figure(figsize=(num_frames_viz * 2.0, total_rows * 2.5))
    gs = gridspec.GridSpec(total_rows, num_frames_viz, hspace=-0.15, wspace=-0.3,
                          left=0.005, right=0.995, top=0.99, bottom=0.01)

    if dataset_type == 'h36m':
        bone_connections = H36M_BONE_CONNECTIONS
    elif dataset_type == 'cmu':
        bone_connections = CMU_BONE_CONNECTIONS
    else:
        bone_connections = H36M_BONE_CONNECTIONS

    row = 0
    for block_idx, block in enumerate(block_data):
        x = block['x']
        y_val = block['y']
        x_recon = block['x_recon']
        perturbation_data = block['perturbation_data']
        label = (action_labels[block_idx] if action_labels and block_idx < len(action_labels)
                 else f"Action {y_val}")

        T_b, _ = x.shape
        x_viz = x.reshape(T_b, num_joints, 3).numpy()
        x_recon_viz = x_recon.reshape(T_b, num_joints, 3).numpy()
        # Use same number of columns; clip frame indices to this sequence's length
        frame_idx_local = np.array([min(f, T_b - 1) for f in frame_indices])

        all_joints = x_viz[frame_idx_local].reshape(-1, 3)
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

        # Row 0: Original + Reconstruction
        for col, frame_idx in enumerate(frame_idx_local):
            ax = fig.add_subplot(gs[row, col], projection='3d')
            plot_skeleton_frame(
                x_viz[frame_idx], ax, dataset_type=dataset_type,
                color_joints='black', color_bones='black',
            )
            joints_3d = x_recon_viz[frame_idx]
            plot_x = joints_3d[:, 0]
            plot_y = joints_3d[:, 2]
            plot_z = joints_3d[:, 1]
            for i, j in bone_connections:
                xs = [plot_x[i], plot_x[j]]
                ys = [plot_y[i], plot_y[j]]
                zs = [plot_z[i], plot_z[j]]
                ax.plot(xs, ys, zs, color='red', linewidth=2, alpha=0.7)
            ax.scatter(plot_x, plot_y, plot_z, c='red', s=20, alpha=0.9,
                      edgecolors='black', linewidths=0.5)
            ax.set_xlim([mid_x - max_range, mid_x + max_range])
            ax.set_ylim([mid_y - max_range, mid_y + max_range])
            ax.set_zlim([mid_z - max_range, mid_z + max_range])
            ax.set_axis_off()
            ax.patch.set_alpha(0.0)
            if col == 0:
                ax.text2D(0.02, 0.98, f'{label} - Original + Recon',
                         transform=ax.transAxes, fontsize=12, verticalalignment='top', fontweight='bold')
        row += 1

        # Perturbation rows
        for pert in perturbation_data:
            x_pert_viz = pert['sequence'].reshape(T_b, num_joints, 3).numpy()
            mask = pert['mask']
            mask_per_joint = mask.squeeze().cpu().numpy()
            for col, frame_idx in enumerate(frame_idx_local):
                ax = fig.add_subplot(gs[row, col], projection='3d')
                joint_mask = mask_per_joint[frame_idx]
                plot_skeleton_frame(
                    x_viz[frame_idx], ax, dataset_type=dataset_type,
                    color_joints='lightgray', color_bones='lightgray',
                )
                plot_skeleton_frame(
                    x_pert_viz[frame_idx], ax, dataset_type=dataset_type,
                    color_joints='blue', color_bones='blue',
                )
                unmasked_indices = np.where(joint_mask == 1)[0]
                if len(unmasked_indices) > 0:
                    joints_3d = x_viz[frame_idx]
                    px = joints_3d[unmasked_indices, 0]
                    py = joints_3d[unmasked_indices, 2]
                    pz = joints_3d[unmasked_indices, 1]
                    ax.scatter(px, py, pz, c='hotpink', s=30, alpha=0.9,
                               edgecolors='black', linewidths=0.5, marker='o')
                ax.set_xlim([mid_x - max_range, mid_x + max_range])
                ax.set_ylim([mid_y - max_range, mid_y + max_range])
                ax.set_zlim([mid_z - max_range, mid_z + max_range])
                ax.set_axis_off()
                ax.patch.set_alpha(0.0)
                if col == 0:
                    ax.text2D(0.02, 0.98, pert['name'].replace('_', ' ').title(),
                             transform=ax.transAxes, fontsize=12, verticalalignment='top', fontweight='bold')
            row += 1

    plt.suptitle('Manifold Perturbations - Multiple Actions', fontsize=14, y=0.995)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def animate_perturbations(
    model,
    x: torch.Tensor,
    y: int,
    perturbations: List[str],
    output_path: Path,
    dataset_type: str,
    device: torch.device,
    fps: float = 5.0,
    use_gt_for_unmasked: bool = False,
) -> None:
    """Generate a .gif animation of perturbed skeleton sequences.

    Each GIF frame shows all perturbation rows at a single timestep, animated
    through the full sequence.  Layout per frame:
      - Row 0 : Original (black) + Reconstruction (red) overlay
      - Row 1+ : Original (pale gray) + each perturbation (blue) overlay,
                 with hot-pink dots marking the unmasked (context) joints.

    Axis limits are fixed globally across ALL timesteps and ALL sequences so the
    skeleton moves naturally without per-frame rescaling.

    Args:
        model        : LieVAE model (eval mode).
        x            : Input sequence, shape (T, D).
        y            : Action label (integer).
        perturbations: List of perturbation names, e.g. ['right_arm', 'upper_body'].
        output_path  : Destination .gif path.
        dataset_type : 'h36m', '3dpw', 'cmu', 'ntu25', 'ntu120'.
        device       : Torch device.
        fps          : Frames per second for the GIF (default 5).
        use_gt_for_unmasked: If True, unmasked joints are taken from GT (no recon
                             noise); masked joints are autoregressive.
    """
    import io
    try:
        from PIL import Image
    except ImportError:
        raise ImportError("Pillow is required for GIF export: pip install Pillow")

    T, D = x.shape
    num_joints = D // 3

    # ── 1. Generate all perturbation sequences ────────────────────────────────
    perturbation_data = []
    for pert_name in perturbations:
        try:
            mask = create_perturbation_mask(
                pert_name, T, num_joints, num_persons=1,
                dataset_type=dataset_type, device=device,
            )
            x_perturbed, x_masked_input = generate_manifold_perturbation(
                model, x, torch.tensor(y), mask, device,
                use_gt_for_unmasked=use_gt_for_unmasked,
            )
            perturbation_data.append({
                'name': pert_name,
                'sequence': x_perturbed,          # (T, D) cpu tensor
                'mask': mask,                      # (1, T, V, 1)
            })
        except Exception as e:
            print(f"  Warning: skipping '{pert_name}' in animation: {e}")

    if not perturbation_data:
        print("Warning: no perturbations generated, skipping animation")
        return

    x_recon = generate_reconstruction(model, x, torch.tensor(y), device)

    # ── 2. Reshape to (T, V, 3) numpy arrays ─────────────────────────────────
    x_viz      = x.numpy().reshape(T, num_joints, 3)
    x_recon_viz = x_recon.numpy().reshape(T, num_joints, 3)
    pert_vizes  = [p['sequence'].numpy().reshape(T, num_joints, 3) for p in perturbation_data]
    mask_arrays = [p['mask'].squeeze().cpu().numpy() for p in perturbation_data]  # (T, V)

    # ── 3. Global fixed axis limits (across ALL frames + ALL sequences) ───────
    all_pts = np.concatenate(
        [x_viz.reshape(-1, 3)] + [pv.reshape(-1, 3) for pv in pert_vizes],
        axis=0,
    )
    # Coordinate remapping used in plot_skeleton_frame:
    #   matplotlib X ← data[:,0]   (left-right)
    #   matplotlib Y ← data[:,2]   (depth / forward-back)
    #   matplotlib Z ← data[:,1]   (height / up-down)
    cx = (all_pts[:, 0].max() + all_pts[:, 0].min()) / 2
    cy = (all_pts[:, 2].max() + all_pts[:, 2].min()) / 2  # note: data z → mpl y
    cz = (all_pts[:, 1].max() + all_pts[:, 1].min()) / 2  # note: data y → mpl z
    half = max(
        all_pts[:, 0].max() - all_pts[:, 0].min(),
        all_pts[:, 1].max() - all_pts[:, 1].min(),
        all_pts[:, 2].max() - all_pts[:, 2].min(),
    ) / 2.0 * 1.15  # 15 % padding

    xlim = [cx - half, cx + half]
    ylim = [cy - half, cy + half]  # mpl y = data z
    zlim = [cz - half, cz + half]  # mpl z = data y

    # Bone connections
    if dataset_type == 'h36m':
        bones = H36M_BONE_CONNECTIONS
    elif dataset_type == 'cmu':
        bones = CMU_BONE_CONNECTIONS
    else:
        bones = H36M_BONE_CONNECTIONS

    num_rows = len(perturbation_data) + 1

    # ── 4. Helper: draw one skeleton on an axis ───────────────────────────────
    def _draw(ax, joints, color_j, color_b, alpha=0.85, s=10):
        px, py, pz = joints[:, 0], joints[:, 2], joints[:, 1]
        for i, j in bones:
            ax.plot([px[i], px[j]], [py[i], py[j]], [pz[i], pz[j]],
                    color=color_b, linewidth=1.8, alpha=alpha)
        ax.scatter(px, py, pz, c=color_j, s=s, alpha=alpha,
                   edgecolors='black', linewidths=0.3)

    def _fix_ax(ax, title=None):
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_zlim(zlim)
        ax.set_axis_off()
        ax.patch.set_alpha(0.0)
        ax.view_init(elev=15, azim=45)
        if title:
            ax.set_title(title, fontsize=8, pad=1)

    # ── 5. Render each timestep to a PIL image ────────────────────────────────
    gif_frames = []
    for t in range(T):
        fig = plt.figure(figsize=(6.0, num_rows * 4.0))
        fig.patch.set_facecolor('white')

        # Row 0: original + reconstruction
        ax0 = fig.add_subplot(num_rows, 1, 1, projection='3d')
        _draw(ax0, x_viz[t],      'black', 'dimgray')
        _draw(ax0, x_recon_viz[t], 'red',   'red',  alpha=0.65)
        _fix_ax(ax0, title='Original (black) + Recon (red)')

        # Rows 1..N: each perturbation
        for row_i, (pert, pv, mask_seq) in enumerate(
                zip(perturbation_data, pert_vizes, mask_arrays), start=1):
            ax = fig.add_subplot(num_rows, 1, row_i + 1, projection='3d')

            # Base skeleton (pale gray)
            _draw(ax, x_viz[t], 'lightgray', 'lightgray', alpha=0.5, s=6)
            # Perturbed (blue)
            _draw(ax, pv[t], 'royalblue', 'royalblue')
            # Hot-pink dots: context (unmasked) joints
            unmasked = np.where(mask_seq[t] == 1)[0]
            if len(unmasked):
                jnt = x_viz[t]
                ax.scatter(jnt[unmasked, 0], jnt[unmasked, 2], jnt[unmasked, 1],
                           c='hotpink', s=30, alpha=0.95,
                           edgecolors='black', linewidths=0.5, zorder=5)

            label = pert['name'].replace('_', ' ').title()
            _fix_ax(ax, title=label)

        fig.suptitle(
            f'Action {y}  ·  frame {t + 1}/{T}  ·  '
            f'{"GT-context" if use_gt_for_unmasked else "autoregressive"}',
            fontsize=8, y=1.0,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.99])

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
        buf.seek(0)
        gif_frames.append(Image.open(buf).copy())
        plt.close(fig)
        buf.close()

    # ── 6. Save GIF ───────────────────────────────────────────────────────────
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(1000 / fps)
    gif_frames[0].save(
        output_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,   # keep full quality; set True to reduce file size
    )
    print(f"Saved GIF ({len(gif_frames)} frames @ {fps:.1f} fps): {output_path}")
