"""PyTorch Lightning callback for generating perturbation visualizations.

This callback generates validation visualizations showing:
- Row 1: Original sequence
- Row 2: Reconstruction overlaid on original
- Rows 3+: Perturbations (decoded masked latents) for each body part
"""

from pathlib import Path
from typing import Optional
import random

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class PerturbationVisualizationCallback(Callback):
    """Generate and save perturbation visualizations during validation.
    
    Creates multi-row visualizations showing original, reconstruction, and
    perturbations for various body parts.
    
    Args:
        num_sequences: Number of sequences to visualize per epoch.
        num_frames: Number of frames to show per sequence.
        perturbations: List of perturbation types (e.g., ['right_arm', 'upper_body', 'lower_body']).
        show_masked_input: Whether to show purple masked input skeleton for debugging (default: True).
        save_dir: Directory to save visualizations (default: work_dir/visualizations).
    """
    
    def __init__(
        self,
        num_sequences: int = 2,
        num_frames: int = 10,
        perturbations: Optional[list] = None,
        show_masked_input: bool = True,
        save_dir: Optional[Path] = None,
    ):
        super().__init__()
        self.num_sequences = num_sequences
        self.num_frames = num_frames
        self.perturbations = perturbations or ['right_arm', 'upper_body', 'lower_body']
        self.show_masked_input = show_masked_input
        self.save_dir = save_dir
        self.val_batches = None
        
    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Generate visualizations at the end of each validation epoch."""
        # Only generate on rank 0 in DDP
        if trainer.global_rank != 0:
            return
        
        # Check if we should generate visualizations
        if not self._should_generate(trainer, pl_module):
            return
        
        # Get dataset type
        dataset_type = pl_module._detect_dataset_type()
        
        # Set save directory
        if self.save_dir is None:
            work_dir = Path(pl_module.config['output']['work_dir'])
            viz_dir = work_dir / 'visualizations' / f'epoch_{trainer.current_epoch:03d}'
        else:
            viz_dir = self.save_dir / f'epoch_{trainer.current_epoch:03d}'
        
        viz_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nGenerating {self.num_sequences} validation visualizations...")
        
        # Collect validation batches (cache them for efficiency)
        if self.val_batches is None:
            self.val_batches = list(trainer.val_dataloaders)
        
        # Select diverse batches
        sample_batch_indices = self._select_diverse_batches(self.val_batches)
        
        wandb_images = []
        
        for i, batch_idx in enumerate(sample_batch_indices):
            batch = self.val_batches[batch_idx]
            
            # Move batch to device
            x = batch['x'][0].to(pl_module.device)  # (T, D)
            y = batch['y'][0].to(pl_module.device)  # scalar
            T, D = x.shape
            num_joints = D // 3
            
            # Get action label
            action_label = self._get_action_label(y.item(), dataset_type)
            
            # Generate reconstruction
            x_recon = self._generate_reconstruction(pl_module, x, y, T, D)
            
            # Generate perturbations
            perturbations_dict, masked_inputs_dict = self._generate_perturbations(
                pl_module, x, y, T, D, num_joints, dataset_type
            )
            
            # Create visualization
            if perturbations_dict:
                save_path = viz_dir / f'sample_{i:02d}_perturbations.png'
                self._create_visualization(
                    x, x_recon, perturbations_dict, masked_inputs_dict, save_path,
                    action_label, dataset_type, self.num_frames
                )
                
                # Add to WandB
                if trainer.logger is not None:
                    try:
                        import wandb
                        wandb_images.append(wandb.Image(str(save_path), caption=f"Sample {i}"))
                    except ImportError:
                        pass
        
        # Log to WandB
        if wandb_images and trainer.logger is not None:
            try:
                import wandb
                wandb.log({"val/perturbations": wandb_images}, step=trainer.global_step)
            except ImportError:
                pass
        
        print(f"✓ Saved {len(wandb_images)} visualizations to {viz_dir}")
    
    def _should_generate(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> bool:
        """Check if visualizations should be generated."""
        output_config = pl_module.config.get('output', {})
        return output_config.get('save_visualizations', True)
    
    def _select_diverse_batches(self, val_batches: list) -> list:
        """Select diverse batches from different actions."""
        action_to_batch_indices = {}
        
        for batch_idx, batch in enumerate(val_batches):
            # Get most common action in this batch
            actions = batch['y'].cpu().numpy()
            most_common_action = int(np.bincount(actions).argmax())
            
            if most_common_action not in action_to_batch_indices:
                action_to_batch_indices[most_common_action] = []
            action_to_batch_indices[most_common_action].append(batch_idx)
        
        # Sample batches from different actions
        sample_batch_indices = []
        for action_id in sorted(action_to_batch_indices.keys()):
            if len(sample_batch_indices) >= self.num_sequences:
                break
            batch_idx = random.choice(action_to_batch_indices[action_id])
            sample_batch_indices.append(batch_idx)
        
        return sample_batch_indices
    
    def _get_action_label(self, action_id: int, dataset_type: str) -> str:
        """Get action label for visualization title."""
        if dataset_type in ['h36m', 'cmu', '3dpw']:
            return f"Action {action_id}"
        elif dataset_type in ['ntu25', 'ntu120']:
            try:
                from manifoldshap.visualization import get_action_name
                return get_action_name(action_id)
            except:
                return f"Action {action_id}"
        return f"Action {action_id}"
    
    @torch.no_grad()
    def _generate_reconstruction(
        self, pl_module: pl.LightningModule, x: torch.Tensor,
        y: torch.Tensor, T: int, D: int
    ) -> torch.Tensor:
        """Generate reconstruction of the sequence."""
        model = pl_module.vae
        y_onehot = F.one_hot(y.long().unsqueeze(0), num_classes=model.num_actions).float()
        model.init_hidden(num_samples=1)
        
        x_recon = []
        prior_vec = torch.zeros((1, D), device=pl_module.device)
        
        for t in range(T):
            # Build condition
            condition_vec = y_onehot
            if model.time_counter:
                time_counter = t / (T - 1) if T > 1 else 0.0
                time_counter_vec = torch.full((1, 1), time_counter, device=pl_module.device)
                condition_vec = torch.cat([y_onehot, time_counter_vec], dim=1)
            
            # Posterior pass
            h_posterior = torch.cat([x[t].unsqueeze(0), condition_vec], dim=1)
            z_t, mu, logvar, _ = model.posterior_net(h_posterior)
            
            # Decode
            h_prior = torch.cat([prior_vec, condition_vec], dim=1)
            h_decoder = torch.cat([h_prior, z_t], dim=1)
            x_pred, _ = model.decoder(h_decoder)
            
            x_recon.append(x_pred)
            prior_vec = x_pred
        
        return torch.cat(x_recon, dim=0).cpu()  # (T, D)
    
    @torch.no_grad()
    def _generate_perturbations(
        self, pl_module: pl.LightningModule, x: torch.Tensor,
        y: torch.Tensor, T: int, D: int, num_joints: int, dataset_type: str
    ) -> tuple[dict, dict]:
        """Generate perturbations for various body parts.
        
        Returns:
            tuple: (perturbations dict, masked_inputs dict)
        """
        from manifoldshap.perturbations.coalition import spatial_mask, apply_mask
        
        perturbations = {}
        masked_inputs = {}  # Store masked inputs for debugging visualization
        model = pl_module.vae
        y_onehot = F.one_hot(y.long().unsqueeze(0), num_classes=model.num_actions).float()
        
        for pert_name in self.perturbations:
            try:
                # Create spatial mask
                # keep=False means we MASK these body parts (set to -1), keeping everything else
                mask = spatial_mask(
                    batch_size=1,
                    temporal_frames=T,
                    num_joints=num_joints,
                    num_persons=1,
                    body_parts=[pert_name],
                    keep=False,  # MASK the specified body parts
                    dataset=dataset_type,
                    device=pl_module.device,
                )
                
                # Apply mask to input
                x_reshaped = x.unsqueeze(0).view(1, T, num_joints, 3).permute(0, 3, 1, 2).unsqueeze(-1)
                x_masked = apply_mask(x_reshaped, mask, mask_value=-1.0)
                x_masked_flat = x_masked.permute(0, 2, 3, 1, 4).reshape(1, T, D)
                
                # Store masked input for visualization
                masked_inputs[pert_name] = x_masked_flat.squeeze(0).cpu()  # (T, D)
                
                # Generate perturbation using masked encoder
                model.init_hidden(num_samples=1)
                x_pert = []
                prior_vec = torch.zeros((1, D), device=pl_module.device)
                
                for t in range(T):
                    # Build condition
                    condition_vec = y_onehot
                    if model.time_counter:
                        time_counter = t / (T - 1) if T > 1 else 0.0
                        time_counter_vec = torch.full((1, 1), time_counter, device=pl_module.device)
                        condition_vec = torch.cat([y_onehot, time_counter_vec], dim=1)
                    
                    # Sample from masked encoder
                    h_masked = torch.cat([x_masked_flat[:, t], condition_vec], dim=1)
                    weights_r, mus_r, logvars_r = model.masked_encoder(h_masked)
                    
                    # Sample from mixture (pick highest weight component)
                    max_idx = weights_r.argmax(dim=1).item()
                    mu_selected = mus_r[0, max_idx].unsqueeze(0)
                    logvar_selected = logvars_r[0, max_idx].unsqueeze(0)
                    
                    std = torch.exp(0.5 * logvar_selected)
                    eps = torch.randn_like(std)
                    z_t = mu_selected + eps * std
                    
                    # Decode
                    h_prior = torch.cat([prior_vec, condition_vec], dim=1)
                    h_decoder = torch.cat([h_prior, z_t], dim=1)
                    x_pred, _ = model.decoder(h_decoder)
                    
                    x_pert.append(x_pred)
                    prior_vec = x_pred
                
                perturbations[pert_name] = torch.cat(x_pert, dim=0).cpu()  # (T, D)
                
            except Exception as e:
                print(f"Warning: Failed to generate perturbation for {pert_name}: {e}")
                continue
        
        return perturbations, masked_inputs
    
    def _create_visualization(
        self, x: torch.Tensor, x_recon: torch.Tensor, perturbations: dict, masked_inputs: dict,
        save_path: Path, action_label: str, dataset_type: str, num_frames: int
    ):
        """Create and save multi-row visualization."""
        from manifoldshap.visualization import reshape_pose, plot_skeleton_frame
        
        T, D = x.shape
        num_joints = D // 3
        
        # Rows: original, reconstruction, perturbations
        num_rows = 2 + len(perturbations)
        
        fig, axes = plt.subplots(
            num_rows, num_frames,
            figsize=(num_frames * 2, num_rows * 2.5),  # Increased row height for labels
            subplot_kw={'projection': '3d'},
            gridspec_kw={'hspace': 0.4}  # Add vertical space between rows
        )
        
        if num_rows == 1:
            axes = axes.reshape(1, -1)
        elif num_frames == 1:
            axes = axes.reshape(-1, 1)
        
        # Compute global axis limits for equal aspect ratio
        all_joints = []
        for frame_idx in range(num_frames):
            joints_3d = reshape_pose(x[frame_idx].cpu().numpy())
            all_joints.append(joints_3d)
        all_joints = np.concatenate(all_joints, axis=0)
        
        # Get max range across all dimensions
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
        
        # Row 0: Original sequence (green)
        for frame_idx in range(num_frames):
            ax = axes[0, frame_idx]
            joints_3d = reshape_pose(x[frame_idx].cpu().numpy())
            plot_skeleton_frame(joints_3d, ax, dataset_type=dataset_type,
                              color_joints='green', color_bones='green')
            
            # Set equal aspect ratio and remove axes
            ax.set_xlim([mid_x - max_range, mid_x + max_range])
            ax.set_ylim([mid_y - max_range, mid_y + max_range])
            ax.set_zlim([mid_z - max_range, mid_z + max_range])
            ax.set_axis_off()
            
            if frame_idx == 0:
                ax.text2D(0.02, 0.98, 'Original', transform=ax.transAxes,
                         fontsize=12, fontweight='bold', verticalalignment='top')
            if frame_idx < num_frames:
                ax.set_title(f'Frame {frame_idx}', fontsize=9, pad=2)
        
        # Row 1: Reconstruction overlaid on original
        for frame_idx in range(num_frames):
            ax = axes[1, frame_idx]
            
            # Plot original in pale gray
            joints_orig = reshape_pose(x[frame_idx].cpu().numpy())
            plot_skeleton_frame(joints_orig, ax, dataset_type=dataset_type,
                              color_joints='lightgray', color_bones='lightgray')
            
            # Plot reconstruction in red
            joints_recon = reshape_pose(x_recon[frame_idx].numpy())
            plot_skeleton_frame(joints_recon, ax, dataset_type=dataset_type,
                              color_joints='red', color_bones='red')
            
            # Set equal aspect ratio and remove axes
            ax.set_xlim([mid_x - max_range, mid_x + max_range])
            ax.set_ylim([mid_y - max_range, mid_y + max_range])
            ax.set_zlim([mid_z - max_range, mid_z + max_range])
            ax.set_axis_off()
            
            if frame_idx == 0:
                ax.text2D(0.02, 0.98, 'Reconstruction', transform=ax.transAxes,
                         fontsize=12, fontweight='bold', verticalalignment='top')
        
        # Rows 2+: Perturbations with masked inputs overlaid on pale gray original
        colors = ['#3498db', '#e74c3c', '#f39c12']  # blue, red, orange
        
        for pert_idx, (pert_name, x_pert) in enumerate(perturbations.items()):
            row_idx = 2 + pert_idx
            x_masked_input = masked_inputs.get(pert_name)
            color = colors[pert_idx % len(colors)]
            
            for frame_idx in range(num_frames):
                ax = axes[row_idx, frame_idx]
                
                # Plot original in pale gray (background)
                joints_orig = reshape_pose(x[frame_idx].cpu().numpy())
                plot_skeleton_frame(joints_orig, ax, dataset_type=dataset_type,
                                  color_joints='lightgray', color_bones='lightgray')
                
                # Plot masked input in purple (debugging - shows what went to model)
                if self.show_masked_input and x_masked_input is not None:
                    joints_masked = reshape_pose(x_masked_input[frame_idx].numpy())
                    plot_skeleton_frame(joints_masked, ax, dataset_type=dataset_type,
                                      color_joints='purple', color_bones='purple')
                
                # Plot perturbation output in color (final result)
                joints_pert = reshape_pose(x_pert[frame_idx].numpy())
                plot_skeleton_frame(joints_pert, ax, dataset_type=dataset_type,
                                  color_joints=color, color_bones=color)
                
                # Set equal aspect ratio and remove axes
                ax.set_xlim([mid_x - max_range, mid_x + max_range])
                ax.set_ylim([mid_y - max_range, mid_y + max_range])
                ax.set_zlim([mid_z - max_range, mid_z + max_range])
                ax.set_axis_off()
                
                if frame_idx == 0:
                    label = pert_name.replace('_', ' ').title()
                    ax.text2D(0.02, 0.98, label, transform=ax.transAxes,
                             fontsize=12, fontweight='bold', verticalalignment='top')
        
        fig.suptitle(f'Perturbations for {action_label}', fontsize=12, fontweight='bold')
        plt.tight_layout()
        
        # Save to file
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
