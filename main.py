#!/usr/bin/env python3
"""ManifoldSHAP: On-Manifold Shapley Values for Skeleton Action Recognition.

This script orchestrates the complete pipeline for computing on-manifold
Shapley values for skeleton-based action recognition using a VAE-based
approach.

Pipeline Steps:
    1. Load NTU60 skeleton data
    2. Train (or load) the ManifoldVAE model
    3. Generate on-manifold perturbations using the masked encoder
    4. Compute Shapley values for a pre-trained Hyper-GCN classifier

Usage:
    # Full pipeline with training
    python main.py --config configs/vae_ntu60.yaml --mode full

    # Skip training, use existing VAE checkpoint
    python main.py --config configs/vae_ntu60.yaml --mode shap --vae-checkpoint work_dir/vae_ntu60/best_model.pt

    # Train VAE only
    python main.py --config configs/vae_ntu60.yaml --mode train

    # Quick demo (few epochs, small dataset)
    python main.py --config configs/vae_ntu60.yaml --mode demo
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm

# ManifoldSHAP modules
from manifoldshap.data.feeder_ntu import Feeder
from manifoldshap.models import ManifoldVAE
from manifoldshap.losses import compute_elbo_loss, compute_mse_metric
from manifoldshap.perturbations import (
    apply_mask,
    spatial_mask,
    temporal_mask,
    create_coalition_mask,
    sample_coalitions,
    get_body_part_joints,
    DEFAULT_SPATIAL_FEATURES,
)
from manifoldshap.shap import ManifoldSHAP, create_default_feature_groups

# Optional imports
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Logging disabled.")


# =============================================================================
# Configuration
# =============================================================================

def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_device(config: dict, device_override: int = None, no_cuda: bool = False) -> torch.device:
    """Get the torch device based on config and command line arguments.
    
    Priority: command line override > config > default (cuda:0)
    
    Args:
        config: Configuration dictionary.
        device_override: Command line device ID override.
        no_cuda: Force CPU usage.
    
    Returns:
        Torch device.
    """
    if no_cuda:
        return torch.device('cpu')
    
    # Get device ID from override or config
    if device_override is not None:
        device_id = device_override
    else:
        device_id = config.get('training', {}).get('device', 0)
    
    # Handle string 'cpu' in config
    if device_id == 'cpu':
        return torch.device('cpu')
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        print("Warning: CUDA not available, using CPU")
        return torch.device('cpu')
    
    # Validate device ID
    device_id = int(device_id)
    num_gpus = torch.cuda.device_count()
    
    if device_id >= num_gpus:
        print(f"Warning: Requested GPU {device_id} not available (only {num_gpus} GPUs). Using GPU 0.")
        device_id = 0
    
    device = torch.device(f'cuda:{device_id}')
    
    # Print device info
    gpu_name = torch.cuda.get_device_name(device_id)
    gpu_memory = torch.cuda.get_device_properties(device_id).total_memory / 1e9
    print(f"Using device: {device} ({gpu_name}, {gpu_memory:.1f} GB)")
    
    return device


def update_config_for_demo(config: dict) -> dict:
    """Modify config for quick demo mode."""
    config = config.copy()
    config['training']['epochs'] = 5
    config['training']['batch_size'] = 16
    config['data']['debug'] = True  # Use only 100 samples
    config['shapley']['num_samples'] = 10
    config['wandb']['log_interval'] = 10
    return config


# =============================================================================
# Data Loading
# =============================================================================

def create_dataloaders(config: dict, demo_mode: bool = False) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders.
    
    Args:
        config: Configuration dictionary.
        demo_mode: If True, use smaller dataset for testing.
    
    Returns:
        Tuple of (train_loader, val_loader).
    """
    data_config = config['data']
    train_config = config['training']
    val_config = config['validation']
    
    # Training dataset
    train_dataset = Feeder(
        data_path=data_config['path'],
        split='train',
        window_size=data_config['window_size'],
        random_rot=data_config.get('random_rot', True),
        p_interval=data_config.get('p_interval', [0.5, 1.0]),
        debug=data_config.get('debug', False) or demo_mode,
    )
    
    # Validation dataset (no augmentation)
    val_dataset = Feeder(
        data_path=data_config['path'],
        split='test',
        window_size=data_config['window_size'],
        random_rot=False,
        p_interval=[0.95],
        debug=data_config.get('debug', False) or demo_mode,
    )
    
    num_workers = train_config.get('num_workers', 4)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config['batch_size'],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_config['batch_size'],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader


# =============================================================================
# Model Creation
# =============================================================================

def create_vae_model(config: dict, device: torch.device) -> ManifoldVAE:
    """Create VAE model from configuration.
    
    Args:
        config: Configuration dictionary.
        device: Torch device.
    
    Returns:
        ManifoldVAE model.
    """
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
        dropout=model_config.get('dropout', 0.0),
    )
    
    return model.to(device)


def load_vae_checkpoint(
    checkpoint_path: str,
    config: dict,
    device: torch.device,
) -> ManifoldVAE:
    """Load a trained VAE from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file.
        config: Configuration dictionary.
        device: Torch device.
    
    Returns:
        Loaded ManifoldVAE model.
    """
    model = create_vae_model(config, device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded VAE from {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"  Val MSE: {checkpoint.get('val_mse', 'unknown')}")
    
    return model


def load_hypergcn_classifier(config: dict, device: torch.device) -> nn.Module:
    """Load pre-trained Hyper-GCN classifier.
    
    Args:
        config: Configuration dictionary.
        device: Torch device.
    
    Returns:
        Loaded classifier model, or DummyClassifier if loading fails.
    """
    hypergcn_config = config['hypergcn']
    
    try:
        # Add Hyper-GCN to path
        sys.path.insert(0, '/home/papillon/code/Hyper-GCN')
        
        from model.hypergcn_v1 import Model as HyperGCN
        
        # Model parameters matching the checkpoint (see Hyper-GCN config)
        model = HyperGCN(
            num_class=hypergcn_config.get('num_class', 60),
            num_point=hypergcn_config.get('num_point', 25),
            num_person=hypergcn_config.get('num_person', 2),
            hyper_joints=hypergcn_config.get('hyper_joints', 3),
            graph='graph.ntu_rgb_d.Graph',
            graph_args={'labeling_mode': 'virtual_ensemble'},
            in_channels=hypergcn_config.get('in_channels', 3),
        )
        
        checkpoint = torch.load(hypergcn_config['checkpoint'], map_location=device)
        if 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(device)
        model.eval()
        
        print(f"Loaded Hyper-GCN from {hypergcn_config['checkpoint']}")
        return model
        
    except Exception as e:
        print(f"Warning: Could not load Hyper-GCN: {e}")
        print("Using DummyClassifier for demonstration...")
        
        class DummyClassifier(nn.Module):
            """Simple classifier for testing when Hyper-GCN unavailable."""
            def __init__(self, num_class: int = 60):
                super().__init__()
                self.fc = nn.Linear(3, num_class)
            
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # x: (B, C, T, V, M) -> (B, num_class)
                return self.fc(x.mean(dim=(2, 3, 4)))
        
        return DummyClassifier(hypergcn_config['num_class']).to(device)


# =============================================================================
# Training
# =============================================================================

def generate_random_coalition(
    batch_size: int,
    temporal_frames: int = 64,
    num_joints: int = 25,
    num_persons: int = 2,
    device: torch.device = None,
) -> torch.Tensor:
    """Generate a random coalition mask for training.
    
    Args:
        batch_size: Number of samples in batch.
        temporal_frames: Number of temporal frames.
        num_joints: Number of skeleton joints.
        num_persons: Number of persons.
        device: Torch device.
    
    Returns:
        Boolean mask tensor of shape (B, T, V, M).
    """
    # Randomly select body parts to include
    feature_names = DEFAULT_SPATIAL_FEATURES
    sampled = sample_coalitions(feature_names, num_samples=1)[0]
    
    if len(sampled) == 0:
        # If empty coalition, mask everything except torso
        sampled = {'torso'}
    
    # Create mask from selected body parts
    mask = torch.ones(batch_size, temporal_frames, num_joints, num_persons,
                      dtype=torch.bool, device=device)
    
    joints_to_keep = set()
    for part in sampled:
        joints_to_keep.update(get_body_part_joints(part))
    
    for j in range(num_joints):
        if j not in joints_to_keep:
            mask[:, :, j, :] = False
    
    return mask


def train_epoch(
    model: ManifoldVAE,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    config: dict,
    device: torch.device,
    epoch: int,
    use_wandb: bool = False,
) -> Dict[str, float]:
    """Train for one epoch.
    
    Args:
        model: VAE model.
        train_loader: Training data loader.
        optimizer: Optimizer.
        config: Configuration dictionary.
        device: Torch device.
        epoch: Current epoch number.
        use_wandb: Whether to log to wandb.
    
    Returns:
        Dictionary of training metrics.
    """
    model.train()
    
    beta = config['training']['beta']
    log_interval = config['wandb'].get('log_interval', 100)
    model_config = config['model']
    
    total_loss = 0.0
    total_recon = 0.0
    total_kl_qr = 0.0
    total_kl_reg = 0.0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    
    for batch_idx, (data, label, index) in enumerate(pbar):
        data = data.float().to(device)
        B = data.shape[0]
        
        # Generate random coalition mask
        mask = generate_random_coalition(
            B, model_config['temporal_frames'],
            model_config['num_joints'], model_config['num_persons'],
            device=device,
        )
        
        # Apply mask to create x_S
        x_S = apply_mask(data, mask, mask_value=-1.0)
        
        # Compute loss
        optimizer.zero_grad()
        losses = compute_elbo_loss(
            data, x_S, model, mask,
            beta=beta, return_components=True,
        )
        
        loss = losses['loss']
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Accumulate losses
        total_loss += loss.item()
        total_recon += losses['recon_loss'].item()
        total_kl_qr += losses['kl_qr'].item()
        total_kl_reg += losses['kl_reg'].item()
        
        pbar.set_postfix({'loss': loss.item(), 'recon': losses['recon_loss'].item()})
        
        # Log to wandb
        if use_wandb and WANDB_AVAILABLE and batch_idx % log_interval == 0:
            wandb.log({
                'train/batch_loss': loss.item(),
                'train/batch_recon': losses['recon_loss'].item(),
                'train/batch_kl_qr': losses['kl_qr'].item(),
                'train/batch_kl_reg': losses['kl_reg'].item(),
            })
    
    num_batches = len(train_loader)
    return {
        'loss': total_loss / num_batches,
        'recon_loss': total_recon / num_batches,
        'kl_qr': total_kl_qr / num_batches,
        'kl_reg': total_kl_reg / num_batches,
    }


@torch.no_grad()
def validate(
    model: ManifoldVAE,
    val_loader: DataLoader,
    config: dict,
    device: torch.device,
) -> Dict[str, float]:
    """Validate the model.
    
    Args:
        model: VAE model.
        val_loader: Validation data loader.
        config: Configuration dictionary.
        device: Torch device.
    
    Returns:
        Dictionary of validation metrics.
    """
    model.eval()
    
    beta = config['training']['beta']
    num_mse_samples = config['validation'].get('num_mse_samples', 10)
    model_config = config['model']
    
    total_loss = 0.0
    total_mse = 0.0
    num_batches = 0
    
    for data, label, index in tqdm(val_loader, desc='Validation'):
        data = data.float().to(device)
        B = data.shape[0]
        
        # Generate coalition mask for validation
        mask = generate_random_coalition(
            B, model_config['temporal_frames'],
            model_config['num_joints'], model_config['num_persons'],
            device=device,
        )
        x_S = apply_mask(data, mask, mask_value=-1.0)
        
        # Compute loss
        losses = compute_elbo_loss(
            data, x_S, model, mask,
            beta=beta, return_components=True,
        )
        
        # Compute MSE metric
        mse = compute_mse_metric(model, data, x_S, mask, num_samples=num_mse_samples)
        
        total_loss += losses['loss'].item()
        total_mse += mse.item()
        num_batches += 1
    
    return {
        'val_loss': total_loss / num_batches,
        'val_mse': total_mse / num_batches,
    }


def save_checkpoint(
    model: ManifoldVAE,
    optimizer: optim.Optimizer,
    epoch: int,
    val_mse: float,
    config: dict,
    filename: str,
) -> Path:
    """Save model checkpoint.
    
    Args:
        model: VAE model.
        optimizer: Optimizer.
        epoch: Current epoch.
        val_mse: Validation MSE.
        config: Configuration dictionary.
        filename: Checkpoint filename.
    
    Returns:
        Path to saved checkpoint.
    """
    output_dir = Path(config['output']['work_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_mse': val_mse,
        'config': config,
    }
    
    path = output_dir / filename
    torch.save(checkpoint, path)
    return path


def train_vae(
    config: dict,
    device: torch.device,
    use_wandb: bool = False,
    demo_mode: bool = False,
) -> Tuple[ManifoldVAE, Path]:
    """Train the ManifoldVAE model.
    
    Args:
        config: Configuration dictionary.
        device: Torch device.
        use_wandb: Whether to log to wandb.
        demo_mode: Quick demo mode with fewer epochs.
    
    Returns:
        Tuple of (trained model, path to best checkpoint).
    """
    print("\n" + "="*60)
    print("STEP 1: Training ManifoldVAE")
    print("="*60)
    
    # Initialize wandb
    if use_wandb and WANDB_AVAILABLE:
        wandb.init(
            project=config['wandb']['project'],
            entity=config['wandb'].get('entity'),
            config=config,
            job_type='train',
        )
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(config, demo_mode)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Create model
    model = create_vae_model(config, device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create optimizer and scheduler
    train_config = config['training']
    optimizer = optim.Adam(
        model.parameters(),
        lr=train_config['lr'],
        weight_decay=train_config.get('weight_decay', 1e-4),
    )
    
    if train_config.get('lr_scheduler', 'cosine') == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=train_config['epochs'], eta_min=train_config['lr'] * 0.01,
        )
    else:
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=train_config.get('lr_decay_steps', [100, 150]),
            gamma=train_config.get('lr_decay_rate', 0.1),
        )
    
    # Training loop
    num_epochs = train_config['epochs']
    save_interval = config['wandb'].get('save_interval', 10)
    best_mse = float('inf')
    best_checkpoint_path = None
    
    for epoch in range(num_epochs):
        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, config, device, epoch, use_wandb
        )
        
        # Validate
        val_metrics = validate(model, val_loader, config, device)
        
        # Update scheduler
        scheduler.step()
        
        # Log metrics
        if use_wandb and WANDB_AVAILABLE:
            wandb.log({
                'epoch': epoch,
                'train/loss': train_metrics['loss'],
                'train/recon_loss': train_metrics['recon_loss'],
                'val/loss': val_metrics['val_loss'],
                'val/mse': val_metrics['val_mse'],
                'lr': optimizer.param_groups[0]['lr'],
            })
        
        print(f'Epoch {epoch}: train_loss={train_metrics["loss"]:.4f}, '
              f'val_mse={val_metrics["val_mse"]:.4f}')
        
        # Save best model
        if val_metrics['val_mse'] < best_mse:
            best_mse = val_metrics['val_mse']
            best_checkpoint_path = save_checkpoint(
                model, optimizer, epoch, best_mse, config, 'best_model.pt'
            )
            print(f'  Saved best model (MSE: {best_mse:.4f})')
        
        # Save periodic checkpoint
        if (epoch + 1) % save_interval == 0:
            save_checkpoint(
                model, optimizer, epoch, val_metrics['val_mse'], config,
                f'checkpoint_epoch{epoch}.pt'
            )
    
    # Save final model
    final_path = save_checkpoint(
        model, optimizer, num_epochs - 1, val_metrics['val_mse'], config, 'last_model.pt'
    )
    
    if use_wandb and WANDB_AVAILABLE:
        wandb.finish()
    
    print(f"\nTraining complete! Best model saved to: {best_checkpoint_path}")
    return model, best_checkpoint_path or final_path


# =============================================================================
# SHAP Computation
# =============================================================================

def get_feature_groups_from_config(config: dict) -> Dict:
    """Get feature groups from configuration.
    
    Args:
        config: Configuration dictionary.
    
    Returns:
        Dictionary mapping feature names to their specifications.
    """
    shapley_config = config.get('shapley', {})
    
    feature_groups = {}
    
    # Add spatial features
    for part in shapley_config.get('spatial_features', []):
        feature_groups[part] = {'type': 'spatial', 'parts': [part]}
    
    # Add temporal features
    for name in shapley_config.get('temporal_features', []):
        if name.startswith('frames_'):
            parts = name.split('_')
            start = int(parts[1])
            end = int(parts[2]) + 1
            feature_groups[name] = {'type': 'temporal', 'frames': list(range(start, end))}
    
    # Default to spatial features only if nothing specified
    if not feature_groups:
        feature_groups = create_default_feature_groups(
            include_spatial=True, include_temporal=False
        )
    
    return feature_groups


def compute_shap_values(
    vae: ManifoldVAE,
    classifier: nn.Module,
    config: dict,
    device: torch.device,
    sample_indices: List[int] = None,
    spatial_only: bool = True,
) -> List[Dict]:
    """Compute Shapley values for samples.
    
    Args:
        vae: Trained VAE model.
        classifier: Action classifier (e.g., Hyper-GCN).
        config: Configuration dictionary.
        device: Torch device.
        sample_indices: List of sample indices to explain. Default: [0].
        spatial_only: Use only spatial features (faster).
    
    Returns:
        List of explanation dictionaries.
    """
    print("\n" + "="*60)
    print("STEP 2: Computing On-Manifold Shapley Values")
    print("="*60)
    
    if sample_indices is None:
        sample_indices = [0]
    
    # Load test data
    dataset = Feeder(
        data_path=config['data']['path'],
        split='test',
        window_size=config['data']['window_size'],
        random_rot=False,
        debug=config['data'].get('debug', False),
    )
    
    # Get feature groups
    if spatial_only:
        feature_groups = create_default_feature_groups(
            include_spatial=True, include_temporal=False
        )
    else:
        feature_groups = get_feature_groups_from_config(config)
    
    print(f"Feature groups: {list(feature_groups.keys())}")
    
    # Create SHAP calculator
    num_samples = config['shapley'].get('num_samples', 50)
    shap_calculator = ManifoldSHAP(
        vae=vae,
        classifier=classifier,
        feature_groups=feature_groups,
        device=device,
        num_samples=num_samples,
    )
    
    # Compute explanations
    results = []
    
    for idx in sample_indices:
        print(f"\nExplaining sample {idx}...")
        
        data, label, _ = dataset[idx]
        x = torch.tensor(data, dtype=torch.float32).unsqueeze(0).to(device)
        
        # Get target class (predicted class)
        with torch.no_grad():
            output = classifier(x)
            # Handle Hyper-GCN returning (logits, aux_data) tuple
            logits = output[0] if isinstance(output, tuple) else output
            target_class = logits.argmax(dim=-1).item()
        
        print(f"  True label: {label}, Predicted: {target_class}")
        
        # Compute Shapley values
        explanation = shap_calculator.explain_prediction(
            x, target_class=target_class, progress=True
        )
        
        # Print results
        print(f"\n  Shapley Values for sample {idx}:")
        sorted_values = sorted(
            explanation['shapley_values'].items(),
            key=lambda x: abs(x[1]), reverse=True
        )
        for feature, value in sorted_values:
            sign = '+' if value >= 0 else ''
            print(f"    {feature:20s}: {sign}{value:.4f}")
        
        # Store results
        result = {
            'sample_idx': idx,
            'true_label': int(label),
            'target_class': explanation['target_class'],
            'prediction_prob': float(explanation['prediction_prob']),
            'baseline_value': float(explanation['baseline_value']),
            'full_value': float(explanation['full_value']),
            'shapley_values': {k: float(v) for k, v in explanation['shapley_values'].items()},
        }
        results.append(result)
    
    return results


# =============================================================================
# Visualization
# =============================================================================

def visualize_results(
    vae: ManifoldVAE,
    config: dict,
    device: torch.device,
    output_dir: Path,
    max_samples: int = 200,
):
    """Generate latent space visualizations.
    
    Args:
        vae: Trained VAE model.
        config: Configuration dictionary.
        device: Torch device.
        output_dir: Directory for output files.
        max_samples: Maximum samples to visualize.
    """
    print("\n" + "="*60)
    print("STEP 3: Visualizing Latent Space")
    print("="*60)
    
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt
    
    try:
        import plotly.express as px
        PLOTLY_AVAILABLE = True
    except ImportError:
        PLOTLY_AVAILABLE = False
    
    # Load data
    dataset = Feeder(
        data_path=config['data']['path'],
        split='test',
        window_size=config['data']['window_size'],
        random_rot=False,
        debug=config['data'].get('debug', False),
    )
    
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
    
    # Extract latent codes
    all_codes = []
    all_labels = []
    all_types = []
    
    vae.eval()
    samples_collected = 0
    model_config = config['model']
    
    with torch.no_grad():
        for data, label, _ in tqdm(dataloader, desc='Extracting latent codes'):
            if samples_collected >= max_samples:
                break
            
            data = data.float().to(device)
            B = data.shape[0]
            
            # Full sequence
            mu, _ = vae.encoder(data)
            all_codes.append(mu.cpu().numpy())
            all_labels.extend(label.numpy().tolist())
            all_types.extend(['full'] * B)
            
            # Arms masked
            mask = spatial_mask(
                B, model_config['temporal_frames'],
                model_config['num_joints'], model_config['num_persons'],
                body_parts=['left_arm', 'right_arm'], keep=False, device=device,
            )
            x_masked = apply_mask(data, mask, mask_value=-1.0)
            z = vae.masked_encoder.sample(x_masked, mask)
            all_codes.append(z.cpu().numpy())
            all_labels.extend(label.numpy().tolist())
            all_types.extend(['arms_masked'] * B)
            
            samples_collected += B
    
    codes = np.vstack(all_codes)
    labels = np.array(all_labels)
    types = np.array(all_types)
    
    # PCA
    pca = PCA(n_components=2)
    embedding = pca.fit_transform(codes)
    explained = pca.explained_variance_ratio_
    
    print(f"PCA explained variance: {explained[0]:.1%}, {explained[1]:.1%}")
    
    # Save plots
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Matplotlib plot
    plt.figure(figsize=(10, 8))
    for ptype in ['full', 'arms_masked']:
        mask = types == ptype
        plt.scatter(
            embedding[mask, 0], embedding[mask, 1],
            alpha=0.5, s=20, label=ptype
        )
    plt.xlabel(f'PC1 ({explained[0]:.1%})')
    plt.ylabel(f'PC2 ({explained[1]:.1%})')
    plt.title('VAE Latent Space: Full vs Perturbed')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'latent_space.png', dpi=150)
    plt.close()
    
    print(f"Saved: {output_dir / 'latent_space.png'}")
    
    # Interactive plot
    if PLOTLY_AVAILABLE:
        fig = px.scatter(
            x=embedding[:, 0], y=embedding[:, 1],
            color=types,
            title='VAE Latent Space',
            labels={'x': f'PC1 ({explained[0]:.1%})', 'y': f'PC2 ({explained[1]:.1%})'},
        )
        fig.write_html(output_dir / 'latent_space.html')
        print(f"Saved: {output_dir / 'latent_space.html'}")


# =============================================================================
# Main Pipeline
# =============================================================================

def run_full_pipeline(
    config: dict,
    device: torch.device,
    use_wandb: bool = False,
    vae_checkpoint: str = None,
    sample_indices: List[int] = None,
    demo_mode: bool = False,
):
    """Run the complete ManifoldSHAP pipeline.
    
    Args:
        config: Configuration dictionary.
        device: Torch device.
        use_wandb: Whether to log to wandb.
        vae_checkpoint: Path to pre-trained VAE (skip training if provided).
        sample_indices: Sample indices for SHAP computation.
        demo_mode: Quick demo mode.
    """
    print("\n" + "="*60)
    print("ManifoldSHAP: On-Manifold Shapley Values Pipeline")
    print("="*60)
    
    if demo_mode:
        print("\n[DEMO MODE] Using reduced settings for quick testing")
        config = update_config_for_demo(config)
    
    output_dir = Path(config['output']['work_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Train or load VAE
    if vae_checkpoint is not None:
        vae = load_vae_checkpoint(vae_checkpoint, config, device)
        checkpoint_path = Path(vae_checkpoint)
    else:
        vae, checkpoint_path = train_vae(config, device, use_wandb, demo_mode)
    
    # Step 2: Load classifier
    print("\nLoading Hyper-GCN classifier...")
    classifier = load_hypergcn_classifier(config, device)
    
    # Step 3: Compute SHAP values
    if sample_indices is None:
        sample_indices = [0, 1, 2] if not demo_mode else [0]
    
    results = compute_shap_values(
        vae, classifier, config, device,
        sample_indices=sample_indices,
        spatial_only=True,  # Faster computation
    )
    
    # Save SHAP results
    results_path = output_dir / 'shap_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSHAP results saved to: {results_path}")
    
    # Step 4: Visualize latent space
    visualize_results(vae, config, device, output_dir / 'visualizations')
    
    # Summary
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"\nOutputs:")
    print(f"  VAE checkpoint: {checkpoint_path}")
    print(f"  SHAP results: {results_path}")
    print(f"  Visualizations: {output_dir / 'visualizations'}")
    
    return {
        'vae': vae,
        'classifier': classifier,
        'shap_results': results,
        'checkpoint_path': checkpoint_path,
    }


def main():
    parser = argparse.ArgumentParser(
        description='ManifoldSHAP: On-Manifold Shapley Values for Skeleton Action Recognition',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Full pipeline with training
    python main.py --config configs/vae_ntu60.yaml --mode full

    # Skip training, use existing checkpoint
    python main.py --config configs/vae_ntu60.yaml --mode shap --vae-checkpoint work_dir/best_model.pt

    # Quick demo mode
    python main.py --config configs/vae_ntu60.yaml --mode demo

    # Train VAE only
    python main.py --config configs/vae_ntu60.yaml --mode train
        """
    )
    
    parser.add_argument(
        '--config', type=str, required=True,
        help='Path to configuration YAML file'
    )
    parser.add_argument(
        '--mode', type=str, default='full',
        choices=['full', 'train', 'shap', 'demo'],
        help='Pipeline mode: full (train+shap), train, shap, or demo'
    )
    parser.add_argument(
        '--vae-checkpoint', type=str, default=None,
        help='Path to pre-trained VAE checkpoint (skips training)'
    )
    parser.add_argument(
        '--device', type=int, default=0,
        help='GPU device ID (default: 0)'
    )
    parser.add_argument(
        '--samples', type=int, nargs='+', default=[0],
        help='Sample indices for SHAP computation'
    )
    parser.add_argument(
        '--wandb', action='store_true',
        help='Enable wandb logging'
    )
    parser.add_argument(
        '--no-cuda', action='store_true',
        help='Disable CUDA even if available'
    )
    
    args = parser.parse_args()
    
    # Load configuration first (needed for device selection)
    config = load_config(args.config)
    
    # Setup device (command line overrides config)
    device = get_device(config, device_override=args.device, no_cuda=args.no_cuda)
    
    # Run based on mode
    if args.mode == 'demo':
        run_full_pipeline(
            config, device,
            use_wandb=args.wandb,
            vae_checkpoint=args.vae_checkpoint,
            sample_indices=args.samples,
            demo_mode=True,
        )
    
    elif args.mode == 'train':
        train_vae(config, device, use_wandb=args.wandb)
    
    elif args.mode == 'shap':
        if args.vae_checkpoint is None:
            print("Error: --vae-checkpoint required for 'shap' mode")
            sys.exit(1)
        
        vae = load_vae_checkpoint(args.vae_checkpoint, config, device)
        classifier = load_hypergcn_classifier(config, device)
        
        results = compute_shap_values(
            vae, classifier, config, device,
            sample_indices=args.samples,
        )
        
        output_path = Path(config['output']['work_dir']) / 'shap_results.json'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_path}")
    
    elif args.mode == 'full':
        run_full_pipeline(
            config, device,
            use_wandb=args.wandb,
            vae_checkpoint=args.vae_checkpoint,
            sample_indices=args.samples,
        )


if __name__ == '__main__':
    main()
