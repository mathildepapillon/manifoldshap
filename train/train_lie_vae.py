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
import subprocess
import sys
import time
from pathlib import Path
from collections import OrderedDict
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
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
    generate_validation_visualizations,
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


def create_dataloaders(
    config: dict,
    dataset_info: dict = None,
    *,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> tuple:
    """Create dataloaders for training and validation.
    
    Supports two modes:
    1. GGMotion wrappers (for SHAP - exact correspondence with GGMotion)
    2. Native datasets (NTU25LieDataset, NTU120LieDataset)
    
    Args:
        config: Configuration dictionary
        dataset_info: Dataset-specific info from get_dataset_info()
                     (None when using GGMotion wrapper)
        distributed: If True, use DistributedSampler for train and val.
        rank: Rank of this process (for DistributedSampler).
        world_size: Total number of processes (for DistributedSampler).
    
    Returns:
        Tuple of (train_loader, val_loader, train_sampler). train_sampler is None when not distributed.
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
            
            val_split = config.get('validation', {}).get('split', 'test')
            val_dataset = create_cmu_lie_dataset(
                data_path=data_config['path'],
                split=val_split,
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
    
    # Create dataloaders (with optional DistributedSampler for DDP)
    train_sampler = None
    if distributed:
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank, shuffle=True
        )
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=world_size, rank=rank, shuffle=False
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=train_config['batch_size'],
            shuffle=False,
            sampler=train_sampler,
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
            sampler=val_sampler,
            num_workers=train_config.get('num_workers', 4),
            drop_last=False,
            collate_fn=collate_fn,
            pin_memory=True,
        )
    else:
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
    
    return train_loader, val_loader, train_sampler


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
        use_time_mask=model_config.get('use_time_mask', False),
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
    model,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    config: dict,
    device: torch.device,
    epoch: int,
    *,
    rank: int = 0,
    world_size: int = 1,
    dataset_type: str = 'h36m',
) -> dict:
    """Train for one epoch."""
    model.train()
    # DDP wraps the module and does not forward custom methods (e.g. init_hidden)
    model_for_methods = model.module if hasattr(model, 'module') else model
    train_config = config['training']
    model_config = config['model']
    # Reproducible per-rank stochasticity (mask/tf) across epochs
    random.seed(epoch * world_size + rank)
    
    epoch_mse = 0.0
    epoch_kld = 0.0
    epoch_loss = 0.0
    epoch_mpjpe_mm = 0.0  # Add MPJPE tracking
    num_batches = 0
    
    # Get scale factor for MPJPE conversion
    scale = config.get('data', {}).get('ggmotion', {}).get('scale', 100)
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}', disable=(rank != 0))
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
        
        # Initialize hidden states (use unwrapped module for custom methods under DDP)
        model_for_methods.init_hidden(num_samples=B)
        
        # Initial prior is zero vector
        prior_vec = torch.zeros((B, pose_dim), device=device, requires_grad=False)
        
        # Next-step input: tf_ratio = probability of using model prediction (autoregressive), matching action-to-motion
        use_model_pred = random.random() < train_config.get('tf_ratio', 0.6)
        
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
                        joints = get_body_part_joints(body_part, dataset=dataset_type)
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
                        joints = get_body_part_joints(strategy, dataset=dataset_type)
                    except:
                        joints = []
                    
                    # Create mask (True = kept, False = masked)
                    mask_sample = torch.ones(pose_dim // 3, dtype=torch.bool, device=device)
                    for j in joints:
                        if j < pose_dim // 3:
                            mask_sample[j] = False
                
                masks_list.append(mask_sample)
            
            batch_masks = masks_list  # Store for use in timestep loop
        
        # Recurrent forward pass — the full per-timestep loop lives in LieVAE.forward()
        outputs = model_for_methods.forward(
            data, cate_one_hot,
            batch_masks=batch_masks,
            use_kl_qr=use_kl_qr,
            use_model_pred=use_model_pred,
            skip_prob=train_config.get('skip_prob', 0.0),
        )

        # Accumulate per-timestep reconstruction and KLD losses from outputs
        for t in range(T):
            if not outputs['skips'][t]:
                opt_step_cnt += 1
                mse_loss += nn.functional.mse_loss(outputs['reconstructions'][t], data[:, t])
                kld_loss += kl_criterion(
                    outputs['mus'][t], outputs['logvars'][t],
                    outputs['mu_ps'][t], outputs['logvar_ps'][t],
                    B,
                )

        for kl_qr in outputs['kl_qr_list']:
            kl_qr_loss += kl_qr
            kl_qr_cnt += 1

        # Detach reconstructions for MPJPE (no-grad metric; does not affect loss)
        reconstructions = [r.detach() for r in outputs['reconstructions']]
        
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
    model,
    val_loader: DataLoader,
    config: dict,
    device: torch.device,
    *,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> dict:
    """Validate model. When distributed, all-reduces metrics across ranks."""
    model.eval()
    # DDP wraps the module and does not forward custom methods (e.g. init_hidden)
    model_for_methods = model.module if hasattr(model, 'module') else model
    train_config = config['training']
    
    val_mse_sum = 0.0
    val_kld_sum = 0.0
    val_loss_sum = 0.0
    val_mpjpe_sum = 0.0
    num_batches = 0
    
    # Get scale factor for MPJPE conversion
    scale = config.get('data', {}).get('ggmotion', {}).get('scale', 100)
    
    for batch in tqdm(val_loader, desc='Validation', disable=(rank != 0)):
        data = batch['x'].to(device)
        cate_one_hot = batch['y_onehot'].to(device)
        
        B, T, pose_dim = data.shape
        num_joints = pose_dim // 3
        
        model_for_methods.init_hidden(num_samples=B)

        mse_loss = 0.0
        kld_loss = 0.0
        kl_qr_loss = 0.0
        opt_step_cnt = 0
        kl_qr_cnt = 0

        # Pre-generate per-sample random joint masks for the KL-QR monitoring
        # branch. Each sample receives a fixed mask for all timesteps, which
        # mirrors the training strategy format accepted by LieVAE.forward().
        use_kl_qr = train_config.get('use_kl_qr', True)
        batch_masks_val = None
        if use_kl_qr:
            kl_qr_mask_ratio = train_config.get('kl_qr_mask_ratio', 0.3)
            batch_masks_val = [
                torch.rand(pose_dim // 3, device=device) > kl_qr_mask_ratio
                for _ in range(B)
            ]

        # Recurrent forward pass — always autoregressive, no frame skipping.
        outputs = model_for_methods.forward(
            data, cate_one_hot,
            batch_masks=batch_masks_val,
            use_kl_qr=use_kl_qr,
            use_model_pred=True,
            skip_prob=0.0,
        )

        # Accumulate per-timestep losses (validation has no skips)
        for t in range(T):
            opt_step_cnt += 1
            mse_loss += nn.functional.mse_loss(outputs['reconstructions'][t], data[:, t])
            kld_loss += kl_criterion(
                outputs['mus'][t], outputs['logvars'][t],
                outputs['mu_ps'][t], outputs['logvar_ps'][t],
                B,
            )

        for kl_qr in outputs['kl_qr_list']:
            kl_qr_loss += kl_qr
            kl_qr_cnt += 1

        reconstructions = outputs['reconstructions']
        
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
        
        val_mse_sum += mse_loss.item()
        val_kld_sum += kld_loss.item()
        val_loss_sum += total_loss.item()
        
        # Compute MPJPE for this batch (in mm)
        recon_tensor = torch.stack(reconstructions, dim=1)  # (B, T, D)
        data_reshaped = data.view(B, T, num_joints, 3)
        recon_reshaped = recon_tensor.view(B, T, num_joints, 3)
        errors_per_joint = torch.norm(data_reshaped - recon_reshaped, dim=-1)  # (B, T, num_joints)
        mpjpe_batch = errors_per_joint.mean().item() * scale  # Convert to mm
        val_mpjpe_sum += mpjpe_batch
        
        num_batches += 1
    
    if distributed and world_size > 1:
        # All-reduce sums and count so all ranks get global average
        dtype = torch.float64
        for tname, val in (
            ('loss_sum', val_loss_sum),
            ('mse_sum', val_mse_sum),
            ('kld_sum', val_kld_sum),
            ('mpjpe_sum', val_mpjpe_sum),
            ('count', float(num_batches)),
        ):
            t = torch.tensor([val], dtype=dtype, device=device)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
            if tname == 'count':
                num_batches = int(t.item())
            elif tname == 'loss_sum':
                val_loss_sum = t.item()
            elif tname == 'mse_sum':
                val_mse_sum = t.item()
            elif tname == 'kld_sum':
                val_kld_sum = t.item()
            else:
                val_mpjpe_sum = t.item()
        if num_batches == 0:
            num_batches = 1
    else:
        if num_batches == 0:
            num_batches = 1
    
    return {
        'loss': val_loss_sum / num_batches,
        'mse': val_mse_sum / num_batches,
        'kld': val_kld_sum / num_batches,
        'mpjpe_mm': val_mpjpe_sum / num_batches,  # Average MPJPE in mm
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

        # Teacher-forced reconstruction: ground-truth frames are fed back as
        # prior context at each step (use_model_pred=False). This prevents
        # error accumulation and reflects true VAE reconstruction quality.
        outputs = model.forward(data, cate_one_hot, use_model_pred=False)
        recon_tensor = torch.stack(outputs['reconstructions'], dim=1)  # (B, T, D)

    # Convert to numpy
    input_np = data.cpu().numpy()
    recon_np = recon_tensor.cpu().numpy()

    return input_np, recon_np


def main():
    parser = argparse.ArgumentParser(description='Train Lie VAE (Universal)')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--device', type=int, default=None, help='GPU device ID (overrides config)')
    parser.add_argument('--devices', type=int, default=None, help='Number of GPUs for DDP; if >1 and not under torchrun, spawns torchrun and exits')
    parser.add_argument('--device-ids', type=str, default=None, help='Comma-separated GPU IDs to use (e.g. 1,2). Sets CUDA_VISIBLE_DEVICES when using --devices.')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--no-wandb', action='store_true', help='Disable wandb logging')
    parser.add_argument('--wandb', action='store_true', help='Enable wandb logging (for sweeps)')
    
    # Sweep hyperparameters (override config values)
    parser.add_argument('--epochs', type=int, default=None, help='Override training.epochs from config')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--latent_dim', type=int, default=None, help='Latent dimension')
    parser.add_argument('--hidden_size', type=int, default=None, help='Hidden size')
    parser.add_argument('--lambda_kld', type=float, default=None, help='KL divergence weight')
    parser.add_argument('--tf_ratio', type=float, default=None, help='Probability of using model prediction (autoregressive), match action-to-motion')
    parser.add_argument('--weight_decay', type=float, default=None, help='Weight decay')
    parser.add_argument('--skip_prob', type=float, default=None, help='Probability of skipping frame for loss (0 = no skip)')
    parser.add_argument('--num_components', type=int, default=None, help='Number of Gaussian components')
    parser.add_argument('--decoder_layers', type=int, default=None, help='Number of decoder layers')
    parser.add_argument('--posterior_layers', type=int, default=None, help='Number of posterior network layers')
    parser.add_argument('--prior_layers', type=int, default=None, help='Number of prior network layers')
    parser.add_argument('--time_counter', type=lambda x: str(x).lower() == 'true', default=None, help='Use time counter (True/False)')
    parser.add_argument('--use_lie', type=lambda x: str(x).lower() == 'true', default=None, help='Use Lie parameterization (True/False)')
    parser.add_argument('--use_time_mask', type=lambda x: str(x).lower() == 'true', default=None, help='Use time-conditioned mask embedding (True/False)')
    parser.add_argument('--lambda_kl_qr', type=float, default=None, help='KL regularization weight (encoder || masked_encoder)')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override config with CLI parameters if provided
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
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
    if args.use_time_mask is not None:
        config['model']['use_time_mask'] = args.use_time_mask
    if args.lambda_kl_qr is not None:
        config['training']['lambda_kl_qr'] = args.lambda_kl_qr
    
    # Handle wandb flag (for sweeps)
    if args.wandb:
        if 'wandb' not in config:
            config['wandb'] = {}
        config['wandb']['enabled'] = True
    
    # Convenience launcher: --devices N spawns torchrun when not already distributed
    if args.devices is not None and args.devices > 1 and 'RANK' not in os.environ:
        env = os.environ.copy()
        if getattr(args, 'device_ids', None):
            env['CUDA_VISIBLE_DEVICES'] = args.device_ids.strip()
        # torchrun expects: torchrun [options] script_path [script_args]; script path must come before our args
        script_path = Path(__file__).resolve().as_posix()
        result = subprocess.run(
            [sys.executable, '-m', 'torch.distributed.run', '--nproc_per_node', str(args.devices), script_path] + sys.argv[1:],
            env=env,
        )
        sys.exit(result.returncode)
    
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
    
    # Distributed detection and setup
    distributed = (
        torch.distributed.is_available()
        and 'RANK' in os.environ
        and 'WORLD_SIZE' in os.environ
    )
    rank = 0
    world_size = 1
    local_rank = 0
    train_sampler = None
    if distributed:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', rank))
        torch.distributed.init_process_group(backend='nccl')
        device = torch.device(f'cuda:{local_rank}')
        if rank == 0:
            print(f"Distributed: rank={rank}, world_size={world_size}, device={device}")
    else:
        device = get_device(config, args.device)
    
    # Create output directory
    output_dir = Path(config['output']['work_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    # One checkpoint per run: start with a clean dir unless resuming (rank 0 only, then barrier)
    # The dataset-named best checkpoint (e.g. best_checkpoint_h36m.pth) is preserved across runs
    # so that sweep agents can compete for the global best without wiping each other's results.
    global_best_name = f'best_checkpoint_{dataset_type}.pth'
    if not getattr(args, 'resume', None) and (not distributed or rank == 0):
        for p in checkpoint_dir.glob('*.pth'):
            if p.name == global_best_name:
                continue  # Preserve dataset-specific best across sweep runs
            try:
                p.unlink()
            except OSError:
                pass
        for p in checkpoint_dir.glob('*.ckpt'):
            try:
                p.unlink()
            except OSError:
                pass
    if distributed:
        torch.distributed.barrier()

    # Create dataloaders
    if rank == 0:
        print("Creating dataloaders...")
    train_loader, val_loader, train_sampler = create_dataloaders(
        config, dataset_info,
        distributed=distributed, rank=rank, world_size=world_size,
    )
    if rank == 0:
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
    
    # Create model
    if rank == 0:
        print("Creating model...")
    model = create_model(config, device)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    if rank == 0:
        model_for_count = model.module if distributed else model
        print(f"Model parameters: {sum(p.numel() for p in model_for_count.parameters()):,}")
    
    # Unwrapped model for checkpoint save and viz (DDP wraps the module)
    model_for_save = model.module if distributed else model
    
    # Create optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training'].get('weight_decay', 0.00001),
    )
    
    # Initialize wandb (rank 0 only)
    if rank == 0 and not args.no_wandb and config.get('wandb', {}).get('enabled', False):
        wandb.init(
            project=config['wandb'].get('project', 'manifoldshap-lie'),
            entity=config['wandb'].get('entity'),
            name=config['wandb'].get('name'),
            config=config,
        )
        wandb.watch(model_for_save, log='all', log_freq=100)
    
    # Training loop
    best_val_loss = float('inf')
    start_epoch = 1
    
    for epoch in range(start_epoch, config['training']['epochs'] + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, config, device, epoch,
            rank=rank, world_size=world_size,
            dataset_type=dataset_type,
        )
        if rank == 0:
            print(f"\nEpoch {epoch} Train - Loss: {train_metrics['loss']:.4f}, MSE: {train_metrics['mse']:.4f}, KLD: {train_metrics['kld']:.4f}, MPJPE: {train_metrics['mpjpe_mm']:.2f}mm")
        
        # Validate
        val_metrics = validate(model, val_loader, config, device, distributed=distributed, rank=rank, world_size=world_size)
        if rank == 0:
            print(f"Epoch {epoch} Val   - Loss: {val_metrics['loss']:.4f}, MSE: {val_metrics['mse']:.4f}, KLD: {val_metrics['kld']:.4f}, MPJPE: {val_metrics['mpjpe_mm']:.2f}mm")
        
        if distributed:
            torch.distributed.barrier()
        
        # Log to wandb (rank 0 only)
        if rank == 0 and not args.no_wandb and config.get('wandb', {}).get('enabled', False):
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
        
        # Save checkpoint (rank 0 only).
        # Uses a dataset-named file (e.g. best_checkpoint_h36m.pth) that persists across sweep
        # runs. A new run only overwrites it if it achieves a strictly better val_loss than
        # whatever is already stored, so the global best is never lost to a worse sweep agent.
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            if rank == 0:
                checkpoint_path = checkpoint_dir / global_best_name
                # Check stored val_loss to decide whether to overwrite the global best
                stored_val_loss = float('inf')
                if checkpoint_path.exists():
                    try:
                        stored = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
                        stored_val_loss = stored.get('val_loss', float('inf'))
                    except Exception:
                        stored_val_loss = float('inf')
                if val_metrics['loss'] < stored_val_loss:
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model_for_save.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_loss': val_metrics['loss'],
                        'config': config,
                    }, checkpoint_path)
                    print(f"✓ New global best for {dataset_type} (epoch {epoch}, val loss {val_metrics['loss']:.4f} < stored {stored_val_loss:.4f}): {checkpoint_path}")
                    if not args.no_wandb and config.get('wandb', {}).get('enabled', False):
                        try:
                            wandb.save(str(checkpoint_path), base_path=str(checkpoint_dir), policy='now')
                        except Exception as e:
                            print(f"Warning: failed to upload checkpoint to wandb: {e}")
                    # Generate visualizations when saving best model (2 actions, one plot each)
                    if config['output'].get('save_visualizations', True):
                        generate_validation_visualizations(
                            model_for_save, val_loader, config, device, epoch, dataset_type,
                            actions_per_plot=1,
                            sample_mode='sequence',
                            max_actions=2,
                        )
                else:
                    print(f"  Run improved internally (val loss {val_metrics['loss']:.4f}) but global best {stored_val_loss:.4f} still holds")
        
        # Optional periodic checkpoint (rank 0 only)
        if config.get('output', {}).get('save_periodic_checkpoints', False) and rank == 0:
            if epoch % config['wandb'].get('save_interval', 10) == 0:
                checkpoint_path = checkpoint_dir / f'epoch{epoch:03d}.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model_for_save.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_metrics['loss'],
                    'config': config,
                }, checkpoint_path)
                print(f"✓ Saved periodic checkpoint: {checkpoint_path}")

    if rank == 0:
        print("\nTraining complete!")
    if distributed:
        torch.distributed.destroy_process_group()
    if rank == 0 and not args.no_wandb and config.get('wandb', {}).get('enabled', False):
        wandb.finish()


if __name__ == '__main__':
    main()
