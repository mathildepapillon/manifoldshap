#!/usr/bin/env python3
"""Universal training script for Lie VAE - works with any dataset.

This script automatically detects the dataset type from the config file
and uses the appropriate dataloader. Supports:
- NTU25 (NTU RGB+D 60 classes)
- NTU120 (NTU RGB+D 120 classes)
- H36M (Human 3.6M 22 joints)
- 3DPW (3D People in the Wild 23 joints)

Usage:
    python scripts/train_lie_vae_universal.py --config train_configs/lie_vae_h36m.yaml
    python scripts/train_lie_vae_universal.py --config train_configs/lie_vae_3dpw.yaml
    python scripts/train_lie_vae_universal.py --config train_configs/lie_vae_ntu25.yaml
"""

import argparse
import os
import sys
import time
from pathlib import Path
from collections import OrderedDict
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm
import random

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import wandb
from manifoldshap.models.lie_vae import LieVAE
# from manifoldshap.data import (
#     NTU25LieDataset,
#     ntu25_lie_collate_fn,
#     NTU120LieDataset,
#     ntu120_lie_collate_fn,
# )
from manifoldshap.visualization import (
    create_skeleton_figure,
    visualize_perturbations,
)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def detect_dataset_type(config: dict) -> str:
    """Automatically detect dataset type from config.
    
    Returns:
        One of: 'h36m', '3dpw', 'cmu', 'ntu25', 'ntu120'
    """
    # Check model config for num_actions (most reliable indicator)
    num_actions = config['model'].get('num_actions', 60)
    input_size = config['model'].get('input_size', 75)
    
    # Check data path for hints
    data_path = config['data'].get('path', '')
    data_path_lower = data_path.lower()
    
    # Explicit detection by path
    if 'cmu' in data_path_lower:
        return 'cmu'
    if '3dpw' in data_path_lower or '3d_pw' in data_path_lower:
        return '3dpw'
    if 'h36m' in data_path_lower or 'human36m' in data_path_lower:
        return 'h36m'
    if 'ntu120' in data_path_lower:
        return 'ntu120'
    if 'ntu' in data_path_lower and 'ntu120' not in data_path_lower:
        return 'ntu25'
    
    # Detection by input size and num_actions
    if input_size == 75 and num_actions == 8:
        return 'cmu'
    elif input_size == 69 and num_actions == 1:
        return '3dpw'
    elif input_size == 66 and num_actions == 15:
        return 'h36m'
    elif input_size == 75 and num_actions == 120:
        return 'ntu120'
    elif input_size == 75 and num_actions == 60:
        return 'ntu25'
    
    # Default fallback
    print(f"Warning: Could not detect dataset type. Defaulting to ntu25.")
    print(f"  input_size={input_size}, num_actions={num_actions}, path={data_path}")
    return 'ntu25'


def get_dataset_info(dataset_type: str) -> dict:
    """Get dataset-specific information.
    
    Note: H36M, 3DPW, and CMU should use GGMotion wrapper via
    use_ggmotion_wrapper: true in config. This function only
    supports NTU datasets for native loading.
    
    Returns:
        Dict with 'dataset_class', 'collate_fn', 'action_labels'
    """
    if dataset_type == 'ntu25':
        return {
            'dataset_class': NTU25LieDataset,
            'collate_fn': ntu25_lie_collate_fn,
            'action_labels': None,  # Not needed for this script
            'name': 'NTU RGB+D 60',
        }
    elif dataset_type == 'ntu120':
        return {
            'dataset_class': NTU120LieDataset,
            'collate_fn': ntu120_lie_collate_fn,
            'action_labels': None,  # Not needed for this script
            'name': 'NTU RGB+D 120',
        }
    elif dataset_type in ['h36m', '3dpw', 'cmu']:
        raise ValueError(
            f"Dataset type '{dataset_type}' must use GGMotion wrapper.\n"
            f"Set 'use_ggmotion_wrapper: true' in your config file.\n"
            f"Use configs like train_configs/lie_vae_{dataset_type}_shap.yaml"
        )
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


def get_device(config: dict, device_override: int = None) -> torch.device:
    """Get torch device from config or command line override."""
    if device_override is not None:
        device_id = device_override
    else:
        device_id = config.get('training', {}).get('device', 0)
    
    if device_id == 'cpu':
        return torch.device('cpu')
    
    if not torch.cuda.is_available():
        print("Warning: CUDA not available, using CPU")
        return torch.device('cpu')
    
    device_id = int(device_id)
    num_gpus = torch.cuda.device_count()
    
    if device_id >= num_gpus:
        print(f"Warning: GPU {device_id} not available (only {num_gpus} GPUs). Using GPU 0.")
        device_id = 0
    
    device = torch.device(f'cuda:{device_id}')
    gpu_name = torch.cuda.get_device_name(device_id)
    gpu_memory = torch.cuda.get_device_properties(device_id).total_memory / 1e9
    print(f"Using device: {device} ({gpu_name}, {gpu_memory:.1f} GB)")
    
    return device


def create_dataloaders(config: dict, dataset_info: dict = None) -> tuple:
    """Create dataloaders for training and validation.
    
    Supports two modes:
    1. GGMotion wrappers (for SHAP - exact correspondence with GGMotion)
    2. Native datasets (NTU25LieDataset, NTU120LieDataset)
    
    Args:
        config: Configuration dictionary
        dataset_info: Dataset-specific info from get_dataset_info()
                     (None when using GGMotion wrapper)
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    data_config = config['data']
    train_config = config['training']
    
    # Check if using GGMotion wrapper mode (for SHAP analysis)
    use_ggmotion_wrapper = data_config.get('use_ggmotion_wrapper', False)
    
    if use_ggmotion_wrapper:
        # SHAP MODE: Use GGMotion datasets directly via wrapper
        print("\n" + "="*60)
        print("SHAP MODE: Using GGMotion wrapper for exact correspondence")
        print("="*60 + "\n")
        
        # Import from ggmotion wrapper to get updated version with precomputed_mean/std support
        from manifoldshap.loaders.ggmotion.ggmotion_input_wrapper import (
            create_h36m_lie_dataset,
            create_3dpw_lie_dataset,
            create_cmu_lie_dataset,
            ggmotion_input_collate_fn,
        )
        
        dataset_type = detect_dataset_type(config)
        ggmotion_config = data_config.get('ggmotion', {})
        
        # Create datasets using GGMotion wrappers
        # First create training dataset to get normalization statistics
        if dataset_type == 'h36m':
            train_dataset = create_h36m_lie_dataset(
                data_path=data_config['path'],
                split='train',
                **ggmotion_config,
                aug=data_config.get('aug', True),
            )
            # Extract training statistics for validation
            train_mean = train_dataset.mean if hasattr(train_dataset, 'mean') else None
            train_std = train_dataset.std if hasattr(train_dataset, 'std') else None
            
            val_split = config.get('validation', {}).get('split', 'test')
            val_dataset = create_h36m_lie_dataset(
                data_path=data_config['path'],
                split=val_split,
                **ggmotion_config,
                aug=False,
                precomputed_mean=train_mean,
                precomputed_std=train_std,
            )
        elif dataset_type == '3dpw':
            train_dataset = create_3dpw_lie_dataset(
                data_path=data_config['path'],
                split='train',
                **ggmotion_config,
                aug=data_config.get('aug', True),
            )
            # Extract training statistics for validation
            train_mean = train_dataset.mean if hasattr(train_dataset, 'mean') else None
            train_std = train_dataset.std if hasattr(train_dataset, 'std') else None
            
            val_split = config.get('validation', {}).get('split', 'validation')
            val_dataset = create_3dpw_lie_dataset(
                data_path=data_config['path'],
                split=val_split,
                **ggmotion_config,
                aug=False,
                precomputed_mean=train_mean,
                precomputed_std=train_std,
            )
        elif dataset_type == 'cmu':
            train_dataset = create_cmu_lie_dataset(
                data_path=data_config['path'],
                split='train',
                **ggmotion_config,
                aug=data_config.get('aug', True),
            )
            # Extract training statistics for validation
            train_mean = train_dataset.mean if hasattr(train_dataset, 'mean') else None
            train_std = train_dataset.std if hasattr(train_dataset, 'std') else None
            
            val_dataset = create_cmu_lie_dataset(
                data_path=data_config['path'],
                split='test',
                **ggmotion_config,
                aug=False,
                precomputed_mean=train_mean,
                precomputed_std=train_std,
            )
        else:
            raise ValueError(f"Unknown dataset type for GGMotion wrapper: {dataset_type}")
        
        collate_fn = ggmotion_input_collate_fn
    
    else:
        # NATIVE MODE: Use our own dataset implementations (NTU only)
        if dataset_info is None:
            raise ValueError(
                "dataset_info is required for native mode. "
                "This should not happen - check get_dataset_info() call in main()."
            )
        
        dataset_class = dataset_info['dataset_class']
        collate_fn = dataset_info['collate_fn']
        
        # Build dataset kwargs from config
        dataset_kwargs = {
            'data_path': data_config['path'],
            'motion_length': data_config['motion_length'],
            'debug': data_config.get('debug', False),
        }
        
        # Get the dataset class's __init__ signature to only pass valid parameters
        import inspect
        sig = inspect.signature(dataset_class.__init__)
        valid_params = set(sig.parameters.keys()) - {'self'}
        
        # Add dataset-specific parameters if present AND valid for this dataset
        param_map = {
            'num_joints': 'num_joints',
            'scale': 'scale',
            'sample_rate': 'sample_rate',
            'random_rot': 'random_rot',
            'p_interval': 'p_interval',
            'do_offset': 'do_offset',
        }
        
        for config_key, param_name in param_map.items():
            if config_key in data_config and param_name in valid_params:
                dataset_kwargs[param_name] = data_config[config_key]
        
        # Create train dataset
        train_dataset = dataset_class(
            split='train',
            **dataset_kwargs
        )
        
        # Create val dataset
        val_split = config.get('validation', {}).get('split', 'test')
        val_dataset_kwargs = dataset_kwargs.copy()
        val_dataset_kwargs['random_rot'] = False  # No augmentation for validation
        val_dataset_kwargs['p_interval'] = [1.0, 1.0]  # Full sequences
        
        val_dataset = dataset_class(
            split=val_split,
            **val_dataset_kwargs
        )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config['batch_size'],
        shuffle=True,
        num_workers=train_config.get('num_workers', 4),
        drop_last=True,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    
    val_batch_size = train_config.get('val_batch_size', train_config['batch_size'])
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=train_config.get('num_workers', 4),
        drop_last=False,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    
    return train_loader, val_loader


def create_model(config: dict, device: torch.device) -> LieVAE:
    """Create Lie VAE model from config."""
    model_config = config['model']
    train_config = config['training']
    
    model = LieVAE(
        pose_dim=model_config['input_size'],
        latent_dim=model_config['latent_dim'],
        hidden_size=model_config['hidden_size'],
        num_actions=model_config['num_actions'],
        batch_size=train_config['batch_size'],
        device=device,
        prior_layers=model_config.get('prior_layers', 1),
        posterior_layers=model_config.get('posterior_layers', 1),
        decoder_layers=model_config.get('decoder_layers', 2),
        num_components=model_config.get('num_components', 2),
        use_lie=model_config.get('use_lie', True),
        time_counter=model_config.get('time_counter', True),
    )
    
    return model.to(device)


def kl_criterion(
    mu1: torch.Tensor,
    logvar1: torch.Tensor,
    mu2: torch.Tensor,
    logvar2: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Compute KL divergence between two Gaussians."""
    sigma1 = logvar1.mul(0.5).exp()
    sigma2 = logvar2.mul(0.5).exp()
    kld = (
        torch.log(sigma2 / sigma1)
        + (torch.exp(logvar1) + (mu1 - mu2) ** 2) / (2 * torch.exp(logvar2))
        - 1 / 2
    )
    return kld.sum() / batch_size


def train_epoch(
    model: LieVAE,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    config: dict,
    device: torch.device,
    epoch: int,
) -> dict:
    """Train for one epoch."""
    model.train()
    train_config = config['training']
    model_config = config['model']
    
    epoch_mse = 0.0
    epoch_kld = 0.0
    epoch_loss = 0.0
    epoch_mpjpe_mm = 0.0  # Add MPJPE tracking
    num_batches = 0
    
    # Get scale factor for MPJPE conversion
    scale = config['data']['ggmotion'].get('scale', 100)
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, batch in enumerate(pbar):
        data = batch['x'].to(device)  # (B, T, D)
        cate_one_hot = batch['y_onehot'].to(device)  # (B, num_actions)
        
        # #region agent log
        if batch_idx == 0 and epoch == 1:  # First batch of first epoch
            import json
            import time
            with open('/home/papillon/code/manifoldshap/.cursor/debug.log', 'a') as f:
                f.write(json.dumps({"location":"train_lie_vae.py:392","message":"First training batch received","data":{"batch_shape":list(data.shape),"batch_mean":float(data.mean().item()),"batch_std":float(data.std().item()),"batch_min":float(data.min().item()),"batch_max":float(data.max().item())},"timestamp":int(time.time()*1000),"sessionId":"debug-session","runId":"norm-check","hypothesisId":"H3"}) + "\n")
        # #endregion
        
        B, T, pose_dim = data.shape
        num_joints = pose_dim // 3  # For MPJPE calculation
        
        # Initialize hidden states
        model.init_hidden(num_samples=B)
        
        # Initial prior is zero vector
        prior_vec = torch.zeros((B, pose_dim), device=device, requires_grad=False)
        
        # Teacher forcing
        teacher_force = random.random() < train_config.get('tf_ratio', 0.6)
        
        # Loss accumulators
        mse_loss = 0.0
        kld_loss = 0.0
        kl_qr_loss = 0.0
        opt_step_cnt = 0
        kl_qr_cnt = 0
        
        # For MPJPE computation
        reconstructions = []
        
        # Generate per-sample masking strategies for KL regularization (before timestep loop)
        batch_masks = None
        use_kl_qr = train_config.get('use_kl_qr', True)
        if use_kl_qr:
            from manifoldshap.perturbations.body_parts import get_body_part_joints
            
            # Define all masking strategies
            masking_strategies = [
                # Spatial (6 strategies)
                'left_arm', 'right_arm', 'left_leg', 'right_leg',
                'upper_body', 'lower_body',
                # Temporal (3 strategies)
                'first_third', 'second_third', 'third_third',
                # Spatiotemporal (4 strategies)
                'upper_body_first_half', 'upper_body_second_half',
                'lower_body_first_half', 'lower_body_second_half',
                # Random for robustness (1 strategy)
                'random',
            ]
            
            # Sample one strategy per sample in batch
            batch_strategies = [random.choice(masking_strategies) for _ in range(B)]
            
            # Pre-generate masks for each sample
            kl_qr_mask_ratio = train_config.get('kl_qr_mask_ratio', 0.3)
            masks_list = []
            for b in range(B):
                strategy = batch_strategies[b]
                
                if strategy == 'random':
                    # Random per-joint masking
                    mask_sample = torch.rand(pose_dim // 3, device=device) > kl_qr_mask_ratio
                
                elif strategy.endswith('_third'):
                    # Pure temporal masking - will be applied per-timestep
                    mask_sample = ('temporal', strategy)
                
                elif strategy.endswith('_half'):
                    # Spatiotemporal: body part + temporal
                    body_part = strategy.rsplit('_', 2)[0]  # 'upper_body' or 'lower_body'
                    temporal_half = strategy.rsplit('_', 1)[1]  # 'first_half' or 'second_half'
                    
                    # Get joints for body part
                    try:
                        joints = get_body_part_joints(body_part, dataset='h36m')
                    except:
                        joints = []
                    
                    # Create spatial mask (True = kept, False = masked)
                    spatial_mask = torch.ones(pose_dim // 3, dtype=torch.bool, device=device)
                    for j in joints:
                        if j < pose_dim // 3:
                            spatial_mask[j] = False  # Mask this joint
                    
                    mask_sample = ('spatiotemporal', spatial_mask, temporal_half)
                
                else:
                    # Spatial body part masking
                    try:
                        joints = get_body_part_joints(strategy, dataset='h36m')
                    except:
                        joints = []
                    
                    # Create mask (True = kept, False = masked)
                    mask_sample = torch.ones(pose_dim // 3, dtype=torch.bool, device=device)
                    for j in joints:
                        if j < pose_dim // 3:
                            mask_sample[j] = False
                
                masks_list.append(mask_sample)
            
            batch_masks = masks_list  # Store for use in timestep loop
        
        # Recurrent forward pass
        for t in range(T):
            # Build condition vector
            condition_vec = cate_one_hot
            
            if model_config.get('time_counter', True):
                time_counter = t / (T - 1) if T > 1 else 0.0
                time_counter_vec = torch.full((B, 1), time_counter, device=device, requires_grad=False)
                condition_vec = torch.cat([cate_one_hot, time_counter_vec], dim=1)
            
            # Prior input: [prior_vec, condition]
            h_prior = torch.cat([prior_vec, condition_vec], dim=1)
            
            # Posterior input: [ground_truth[t], condition]
            h_posterior = torch.cat([data[:, t], condition_vec], dim=1)
            
            # Forward through networks
            z_t, mu, logvar, _ = model.posterior_net(h_posterior)
            _, mu_p, logvar_p, _ = model.prior_net(h_prior)
            
            # Decoder input: [prior_vec, condition, z_t]
            h_decoder = torch.cat([h_prior, z_t], dim=1)
            x_pred, _ = model.decoder(h_decoder)
            
            # Compute KL divergence between encoder and masked encoder (for regularization)
            if use_kl_qr and batch_masks is not None:
                from manifoldshap.losses.elbo import kl_gaussian_mixture
                
                # Apply per-sample masks to current timestep
                x_t_masked_list = []
                
                for b in range(B):
                    mask_info = batch_masks[b]
                    
                    # Get current frame for this sample
                    x_t_sample = data[b, t]  # (D,)
                    
                    # Determine if this timestep should be masked (for temporal strategies)
                    temporal_mask_active = True
                    
                    if isinstance(mask_info, tuple):
                        if mask_info[0] == 'temporal':
                            # Pure temporal masking
                            strategy = mask_info[1]
                            if strategy == 'first_third':
                                temporal_mask_active = (t < T // 3)
                            elif strategy == 'second_third':
                                temporal_mask_active = (T // 3 <= t < 2 * T // 3)
                            else:  # third_third
                                temporal_mask_active = (t >= 2 * T // 3)
                            # For temporal-only, keep all joints
                            mask_sample = torch.ones(pose_dim // 3, dtype=torch.bool, device=device)
                        
                        elif mask_info[0] == 'spatiotemporal':
                            # Spatiotemporal: (spatial_mask, temporal_half)
                            spatial_mask = mask_info[1]
                            temporal_half = mask_info[2]
                            if temporal_half == 'first_half':
                                temporal_mask_active = (t < T // 2)
                            else:  # second_half
                                temporal_mask_active = (t >= T // 2)
                            mask_sample = spatial_mask
                    else:
                        # Spatial or random masking
                        mask_sample = mask_info
                    
                    # Apply mask
                    if temporal_mask_active:
                        # Reshape and mask
                        x_t_reshaped = x_t_sample.view(pose_dim // 3, 3)  # (V, 3)
                        x_t_masked = x_t_reshaped.clone()
                        x_t_masked[~mask_sample] = -1.0  # Mask out
                        x_t_masked_flat = x_t_masked.reshape(pose_dim)  # (D,)
                    else:
                        # Temporal mask inactive - keep everything
                        x_t_masked_flat = x_t_sample.clone()
                    
                    x_t_masked_list.append(x_t_masked_flat)
                
                # Stack back to batch
                x_t_masked_batch = torch.stack(x_t_masked_list, dim=0)  # (B, D)
                
                # Forward through masked encoder
                h_masked = torch.cat([x_t_masked_batch, condition_vec], dim=1)
                weights_r, mus_r, logvars_r = model.masked_encoder(h_masked)
                
                # Compute KL divergence
                kl_qr = kl_gaussian_mixture(
                    mu, logvar,
                    weights_r, mus_r, logvars_r,
                    reduction='mean'
                )
                kl_qr_loss += kl_qr
                kl_qr_cnt += 1
            
            # Skip with probability
            is_skip = random.random() < train_config.get('skip_prob', 0.0)
            
            if not is_skip:
                opt_step_cnt += 1
                # Reconstruction loss
                mse_loss += nn.functional.mse_loss(x_pred, data[:, t])
                # KL divergence
                kld_loss += kl_criterion(mu, logvar, mu_p, logvar_p, B)
            
            # Store reconstruction for MPJPE (always, even if skipped)
            reconstructions.append(x_pred.detach())
            
            # Teacher forcing or autoregressive
            if teacher_force:
                prior_vec = data[:, t]
            else:
                prior_vec = x_pred
        
        # Average losses
        if opt_step_cnt > 0:
            mse_loss = mse_loss / opt_step_cnt
            kld_loss = kld_loss / opt_step_cnt
        else:
            mse_loss = torch.tensor(0.0, device=device)
            kld_loss = torch.tensor(0.0, device=device)
        
        if kl_qr_cnt > 0:
            kl_qr_loss = kl_qr_loss / kl_qr_cnt
        else:
            kl_qr_loss = torch.tensor(0.0, device=device)
        
        # Compute total loss with KL regularization
        lambda_kld = train_config.get('lambda_kld', 0.01)
        total_loss = mse_loss + lambda_kld * kld_loss
        
        # Add KL regularization term if enabled
        if train_config.get('use_kl_qr', True) and kl_qr_cnt > 0:
            lambda_kl_qr = train_config.get('lambda_kl_qr', 0.01)
            total_loss = total_loss + lambda_kl_qr * kl_qr_loss
        
        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # Accumulate stats
        epoch_mse += mse_loss.item()
        epoch_kld += kld_loss.item()
        epoch_loss += total_loss.item()
        
        # Compute MPJPE for this batch (in mm)
        recon_tensor = torch.stack(reconstructions, dim=1)  # (B, T, D)
        with torch.no_grad():
            data_reshaped = data.view(B, T, num_joints, 3)
            recon_reshaped = recon_tensor.view(B, T, num_joints, 3)
            errors_per_joint = torch.norm(data_reshaped - recon_reshaped, dim=-1)  # (B, T, num_joints)
            mpjpe_batch = errors_per_joint.mean().item() * scale  # Convert to mm
            epoch_mpjpe_mm += mpjpe_batch
        
        num_batches += 1
        
        # Update progress bar with kl_qr if available
        progress_dict = {
            'loss': f'{total_loss.item():.4f}',
            'mse': f'{mse_loss.item():.4f}',
            'kld': f'{kld_loss.item():.4f}',
        }
        if kl_qr_cnt > 0:
            progress_dict['kl_qr'] = f'{kl_qr_loss.item():.4f}'
        pbar.set_postfix(progress_dict)
    
    return {
        'loss': epoch_loss / num_batches,
        'mse': epoch_mse / num_batches,
        'kld': epoch_kld / num_batches,
        'mpjpe_mm': epoch_mpjpe_mm / num_batches,  # Average MPJPE in mm
    }


@torch.no_grad()
def validate(
    model: LieVAE,
    val_loader: DataLoader,
    config: dict,
    device: torch.device,
) -> dict:
    """Validate model."""
    model.eval()
    train_config = config['training']
    model_config = config['model']
    
    val_mse = 0.0
    val_kld = 0.0
    val_loss = 0.0
    val_mpjpe_mm = 0.0  # Add MPJPE tracking
    num_batches = 0
    
    # Get scale factor for MPJPE conversion
    scale = config['data']['ggmotion'].get('scale', 100)
    
    for batch in tqdm(val_loader, desc='Validation'):
        data = batch['x'].to(device)
        cate_one_hot = batch['y_onehot'].to(device)
        
        B, T, pose_dim = data.shape
        num_joints = pose_dim // 3
        
        model.init_hidden(num_samples=B)
        prior_vec = torch.zeros((B, pose_dim), device=device, requires_grad=False)
        
        mse_loss = 0.0
        kld_loss = 0.0
        kl_qr_loss = 0.0
        opt_step_cnt = 0
        kl_qr_cnt = 0
        
        # Accumulate reconstructions for MPJPE computation
        reconstructions = []
        
        for t in range(T):
            condition_vec = cate_one_hot
            
            if model_config.get('time_counter', True):
                time_counter = t / (T - 1) if T > 1 else 0.0
                time_counter_vec = torch.full((B, 1), time_counter, device=device, requires_grad=False)
                condition_vec = torch.cat([cate_one_hot, time_counter_vec], dim=1)
            
            h_prior = torch.cat([prior_vec, condition_vec], dim=1)
            h_posterior = torch.cat([data[:, t], condition_vec], dim=1)
            
            z_t, mu, logvar, _ = model.posterior_net(h_posterior)
            _, mu_p, logvar_p, _ = model.prior_net(h_prior)
            
            h_decoder = torch.cat([h_prior, z_t], dim=1)
            x_pred, _ = model.decoder(h_decoder)
            
            # Compute KL divergence between encoder and masked encoder (for monitoring)
            use_kl_qr = train_config.get('use_kl_qr', True)
            if use_kl_qr:
                from manifoldshap.losses.elbo import kl_gaussian_mixture
                
                # Create random mask for this timestep
                kl_qr_mask_ratio = train_config.get('kl_qr_mask_ratio', 0.3)
                mask = torch.rand(B, 1, pose_dim // 3, 1, device=device) > kl_qr_mask_ratio
                mask = mask.expand(B, 1, pose_dim // 3, 1)  # (B, 1, V, 1)
                
                # Apply mask to current frame
                x_t_reshaped = data[:, t].view(B, pose_dim // 3, 3).unsqueeze(1).permute(0, 3, 1, 2).unsqueeze(-1)  # (B, 3, 1, V, 1)
                x_t_masked_reshaped = x_t_reshaped.clone()
                mask_expanded = mask.unsqueeze(1).expand_as(x_t_masked_reshaped)
                x_t_masked_reshaped[~mask_expanded] = -1.0
                x_t_masked = x_t_masked_reshaped.permute(0, 2, 3, 1, 4).reshape(B, pose_dim)  # (B, D)
                
                # Forward through masked encoder
                h_masked = torch.cat([x_t_masked, condition_vec], dim=1)
                weights_r, mus_r, logvars_r = model.masked_encoder(h_masked)
                
                # Compute KL divergence
                kl_qr = kl_gaussian_mixture(
                    mu, logvar,
                    weights_r, mus_r, logvars_r,
                    reduction='mean'
                )
                kl_qr_loss += kl_qr
                kl_qr_cnt += 1
            
            opt_step_cnt += 1
            mse_loss += nn.functional.mse_loss(x_pred, data[:, t])
            kld_loss += kl_criterion(mu, logvar, mu_p, logvar_p, B)
            
            # Store reconstruction for MPJPE
            reconstructions.append(x_pred)
            
            prior_vec = x_pred  # Always autoregressive for validation
        
        if opt_step_cnt > 0:
            mse_loss = mse_loss / opt_step_cnt
            kld_loss = kld_loss / opt_step_cnt
        
        if kl_qr_cnt > 0:
            kl_qr_loss = kl_qr_loss / kl_qr_cnt
        
        lambda_kld = train_config.get('lambda_kld', 0.01)
        total_loss = mse_loss + lambda_kld * kld_loss
        
        # Add KL regularization term if enabled
        if train_config.get('use_kl_qr', True) and kl_qr_cnt > 0:
            lambda_kl_qr = train_config.get('lambda_kl_qr', 0.01)
            total_loss = total_loss + lambda_kl_qr * kl_qr_loss
        
        val_mse += mse_loss.item()
        val_kld += kld_loss.item()
        val_loss += total_loss.item()
        
        # Compute MPJPE for this batch (in mm)
        recon_tensor = torch.stack(reconstructions, dim=1)  # (B, T, D)
        data_reshaped = data.view(B, T, num_joints, 3)
        recon_reshaped = recon_tensor.view(B, T, num_joints, 3)
        errors_per_joint = torch.norm(data_reshaped - recon_reshaped, dim=-1)  # (B, T, num_joints)
        mpjpe_batch = errors_per_joint.mean().item() * scale  # Convert to mm
        val_mpjpe_mm += mpjpe_batch
        
        num_batches += 1
    
    return {
        'loss': val_loss / num_batches,
        'mse': val_mse / num_batches,
        'kld': val_kld / num_batches,
        'mpjpe_mm': val_mpjpe_mm / num_batches,  # Average MPJPE in mm
    }


def generate_reconstructions(
    model: nn.Module,
    batch: dict,
    config: dict,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate reconstructions for a batch of sequences.
    
    Args:
        model: Lie VAE model.
        batch: Batch dictionary with 'x' and 'y_onehot'.
        config: Configuration dictionary.
        device: Torch device.
    
    Returns:
        Tuple of (input_sequences, reconstructed_sequences) as numpy arrays.
        Both have shape (B, T, D).
    """
    model.eval()
    
    with torch.no_grad():
        data = batch['x'].to(device)  # (B, T, D)
        cate_one_hot = batch['y_onehot'].to(device)  # (B, num_classes)
        
        B, T, pose_dim = data.shape
        model.init_hidden(num_samples=B)
        
        reconstructions = []
        prior_vec = torch.zeros((B, pose_dim), device=device, requires_grad=False)
        
        for t in range(T):
            # Build condition vector
            condition_vec = cate_one_hot
            if config['model'].get('time_counter', True):
                time_counter = t / (T - 1) if T > 1 else 0.0
                time_counter_vec = torch.full((B, 1), time_counter, device=device, requires_grad=False)
                condition_vec = torch.cat([cate_one_hot, time_counter_vec], dim=1)
            
            # Posterior pass (use real data for encoding)
            h_posterior = torch.cat([data[:, t], condition_vec], dim=1)
            z_t, mu, logvar, _ = model.posterior_net(h_posterior)
            
            # Decode
            h_prior = torch.cat([prior_vec, condition_vec], dim=1)
            h_decoder = torch.cat([h_prior, z_t], dim=1)
            x_pred, _ = model.decoder(h_decoder)
            
            reconstructions.append(x_pred)
            
            # Use teacher-forced mode: ground truth as prior for next timestep
            # This prevents error accumulation and shows true VAE reconstruction quality (12.76mm)
            if t < T - 1:
                prior_vec = data[:, t]  # Use ground truth (teacher-forced)
            # Note: For last frame, prior_vec doesn't matter as loop ends
        
        recon_tensor = torch.stack(reconstructions, dim=1)  # (B, T, D)
    
    # Convert to numpy
    input_np = data.cpu().numpy()
    recon_np = recon_tensor.cpu().numpy()
    
    return input_np, recon_np


def generate_validation_visualizations(
    model: nn.Module,
    val_loader: DataLoader,
    config: dict,
    device: torch.device,
    epoch: int,
    dataset_type: str,
) -> None:
    """Generate and save validation perturbation visualizations using modular utils.
    
    Uses the reusable visualization functions from manifoldshap.visualization
    to generate perturbation visualizations during training.
    
    Args:
        model: The Lie VAE model.
        val_loader: Validation data loader.
        config: Configuration dictionary.
        device: Torch device.
        epoch: Current epoch number.
        dataset_type: Dataset type ('h36m', '3dpw', 'cmu', 'ntu25', 'ntu120').
    """
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import wandb
    import random
    
    output_config = config.get('output', {})
    
    # Check if visualization is enabled
    if not output_config.get('save_visualizations', True):
        return
    
    num_frames = output_config.get('viz_frames', 10)
    show_masked_input = output_config.get('show_masked_input', False)
    work_dir = Path(output_config.get('work_dir', './work_dir'))
    
    # Create output directory
    viz_dir = work_dir / 'visualizations' / f'epoch_{epoch:03d}'
    viz_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nGenerating 2 validation visualizations...")
    
    model.eval()
    
    # Collect validation batches and organize by action
    val_batches = list(val_loader)
    num_batches = len(val_batches)
    
    if num_batches == 0:
        print("Warning: No validation batches available")
        return
    
    # Group batches by their most common action (to get diverse actions)
    print("Organizing batches by action for diversity...")
    action_to_batch_indices = {}
    for batch_idx, batch in enumerate(val_batches):
        # Get most common action in this batch
        actions = batch['y'].cpu().numpy()
        most_common_action = int(np.bincount(actions).argmax())
        
        if most_common_action not in action_to_batch_indices:
            action_to_batch_indices[most_common_action] = []
        action_to_batch_indices[most_common_action].append(batch_idx)
    
    # Sample 2 batches from different actions
    sample_batch_indices = []
    for action_id in sorted(action_to_batch_indices.keys()):
        if len(sample_batch_indices) >= 2:  # Only need 2 sequences
            break
        # Pick a random batch from this action
        batch_idx = random.choice(action_to_batch_indices[action_id])
        sample_batch_indices.append(batch_idx)
    
    print(f"Selected {len(sample_batch_indices)} batches from different actions: {sample_batch_indices}")
    
    wandb_images = []
    
    # Define perturbations to generate
    perturbation_types = ['right_arm', 'upper_body', 'lower_body']
    
    for i, batch_idx in enumerate(sample_batch_indices):
        batch = val_batches[batch_idx]
        
        # Get sequence
        x = batch['x'][0]  # (T, D)
        y = batch['y'][0].item()  # scalar
        
        # Get action label if available
        action_label = None
        if dataset_type in ['h36m', 'cmu', '3dpw']:
            action_label = f"Action {y}"
        elif dataset_type in ['ntu25', 'ntu120']:
            try:
                from manifoldshap.visualization import get_action_name
                action_label = get_action_name(y)
            except:
                action_label = f"Action {y}"
        
        # Generate visualization using modular function
        save_path = viz_dir / f'sample_{i:02d}_perturbations.png'
        
        try:
            visualize_perturbations(
                model=model,
                x=x,
                y=y,
                perturbations=perturbation_types,
                output_path=save_path,
                dataset_type=dataset_type,
                device=device,
                show_masked_input=show_masked_input,
                num_frames=num_frames,
            )
            
            # Add to WandB images
            if wandb.run is not None:
                wandb_images.append(wandb.Image(str(save_path), caption=f"Sample {i} - {action_label}"))
        
        except Exception as e:
            print(f"Warning: Failed to generate visualization for sample {i}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Log all images to WandB
    if wandb.run is not None and wandb_images:
        wandb.log({"val/perturbations": wandb_images}, step=epoch)
    
    print(f"✓ Saved {len(wandb_images)} visualizations to {viz_dir}")
    model.train()


def main():
    parser = argparse.ArgumentParser(description='Train Lie VAE (Universal)')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--device', type=int, default=None, help='GPU device ID (overrides config)')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--no-wandb', action='store_true', help='Disable wandb logging')
    parser.add_argument('--wandb', action='store_true', help='Enable wandb logging (for sweeps)')
    
    # Sweep hyperparameters (override config values)
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--latent_dim', type=int, default=None, help='Latent dimension')
    parser.add_argument('--hidden_size', type=int, default=None, help='Hidden size')
    parser.add_argument('--lambda_kld', type=float, default=None, help='KL divergence weight')
    parser.add_argument('--tf_ratio', type=float, default=None, help='Teacher forcing ratio')
    parser.add_argument('--weight_decay', type=float, default=None, help='Weight decay')
    parser.add_argument('--skip_prob', type=float, default=None, help='Skip probability')
    parser.add_argument('--num_components', type=int, default=None, help='Number of Gaussian components')
    parser.add_argument('--decoder_layers', type=int, default=None, help='Number of decoder layers')
    parser.add_argument('--posterior_layers', type=int, default=None, help='Number of posterior network layers')
    parser.add_argument('--prior_layers', type=int, default=None, help='Number of prior network layers')
    parser.add_argument('--time_counter', type=lambda x: str(x).lower() == 'true', default=None, help='Use time counter (True/False)')
    parser.add_argument('--use_lie', type=lambda x: str(x).lower() == 'true', default=None, help='Use Lie parameterization (True/False)')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override config with sweep parameters if provided
    if args.lr is not None:
        config['training']['lr'] = args.lr
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    if args.latent_dim is not None:
        config['model']['latent_dim'] = args.latent_dim
    if args.hidden_size is not None:
        config['model']['hidden_size'] = args.hidden_size
    if args.lambda_kld is not None:
        config['training']['lambda_kld'] = args.lambda_kld
    if args.tf_ratio is not None:
        config['training']['tf_ratio'] = args.tf_ratio
    if args.weight_decay is not None:
        config['training']['weight_decay'] = args.weight_decay
    if args.skip_prob is not None:
        config['training']['skip_prob'] = args.skip_prob
    if args.num_components is not None:
        config['model']['num_components'] = args.num_components
    if args.decoder_layers is not None:
        config['model']['decoder_layers'] = args.decoder_layers
    if args.posterior_layers is not None:
        config['model']['posterior_layers'] = args.posterior_layers
    if args.prior_layers is not None:
        config['model']['prior_layers'] = args.prior_layers
    if args.time_counter is not None:
        config['model']['time_counter'] = args.time_counter
    if args.use_lie is not None:
        config['model']['use_lie'] = args.use_lie
    
    # Handle wandb flag (for sweeps)
    if args.wandb:
        if 'wandb' not in config:
            config['wandb'] = {}
        config['wandb']['enabled'] = True
    
    # Detect dataset type
    dataset_type = detect_dataset_type(config)
    
    # Check if using GGMotion wrapper (for H36M, 3DPW, CMU)
    use_ggmotion_wrapper = config['data'].get('use_ggmotion_wrapper', False)
    
    if use_ggmotion_wrapper:
        # SHAP mode - dataset_info will be set in create_dataloaders
        dataset_info = None
        dataset_name = {
            'h36m': 'Human3.6M (GGMotion wrapper)',
            '3dpw': '3DPW (GGMotion wrapper)',
            'cmu': 'CMU Mocap (GGMotion wrapper)',
        }.get(dataset_type, dataset_type)
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name}")
        print(f"Mode: SHAP (GGMotion wrapper)")
        print(f"{'='*60}\n")
    else:
        # Native mode - only for NTU datasets
        dataset_info = get_dataset_info(dataset_type)
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_info['name']} (type: {dataset_type})")
        print(f"{'='*60}\n")
    
    # Setup
    device = get_device(config, args.device)
    
    # Create output directory
    output_dir = Path(config['output']['work_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(config, dataset_info)
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Create model
    print("Creating model...")
    model = create_model(config, device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training'].get('weight_decay', 0.00001),
    )
    
    # Initialize wandb
    if not args.no_wandb and config.get('wandb', {}).get('enabled', False):
        wandb.init(
            project=config['wandb'].get('project', 'manifoldshap-lie'),
            entity=config['wandb'].get('entity'),
            name=config['wandb'].get('name'),
            config=config,
        )
        wandb.watch(model, log='all', log_freq=100)
    
    # Training loop
    best_val_loss = float('inf')
    start_epoch = 1
    
    for epoch in range(start_epoch, config['training']['epochs'] + 1):
        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, config, device, epoch)
        print(f"\nEpoch {epoch} Train - Loss: {train_metrics['loss']:.4f}, MSE: {train_metrics['mse']:.4f}, KLD: {train_metrics['kld']:.4f}, MPJPE: {train_metrics['mpjpe_mm']:.2f}mm")
        
        # Validate
        val_metrics = validate(model, val_loader, config, device)
        print(f"Epoch {epoch} Val   - Loss: {val_metrics['loss']:.4f}, MSE: {val_metrics['mse']:.4f}, KLD: {val_metrics['kld']:.4f}, MPJPE: {val_metrics['mpjpe_mm']:.2f}mm")
        
        # Log to wandb
        if not args.no_wandb and config.get('wandb', {}).get('enabled', False):
            wandb.log({
                'epoch': epoch,
                'train/loss': train_metrics['loss'],
                'train/mse': train_metrics['mse'],
                'train/kld': train_metrics['kld'],
                'train/mpjpe_mm': train_metrics['mpjpe_mm'],
                'val/loss': val_metrics['loss'],
                'val/mse': val_metrics['mse'],
                'val/kld': val_metrics['kld'],
                'val/mpjpe_mm': val_metrics['mpjpe_mm'],
            })
        
        # Save checkpoint
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            checkpoint_path = checkpoint_dir / f'best_epoch{epoch:03d}_val{val_metrics["loss"]:.4f}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_metrics['loss'],
                'config': config,
            }, checkpoint_path)
            print(f"✓ Saved best checkpoint: {checkpoint_path}")
            
            # Generate visualizations when saving best model
            if config['output'].get('save_visualizations', True):
                generate_validation_visualizations(
                    model, val_loader, config, device, epoch, dataset_type
                )
        
        # Save periodic checkpoint
        if epoch % config['wandb'].get('save_interval', 10) == 0:
            checkpoint_path = checkpoint_dir / f'epoch{epoch:03d}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_metrics['loss'],
                'config': config,
            }, checkpoint_path)
            print(f"✓ Saved checkpoint: {checkpoint_path}")
    
    print("\nTraining complete!")
    if not args.no_wandb and config.get('wandb', {}).get('enabled', False):
        wandb.finish()


if __name__ == '__main__':
    main()
