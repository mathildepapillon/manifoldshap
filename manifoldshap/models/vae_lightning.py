"""PyTorch Lightning module for ManifoldSHAP VAE training.

This module wraps the ManifoldVAE model in a Lightning module for easy
distributed training across multiple GPUs with DDP.
"""

from typing import Dict, Optional, List, Any, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pytorch_lightning as pl

from .vae import ManifoldVAE
from .transformer_vae import TransformerVAE
from ..losses import compute_elbo_loss, compute_mse_metric
from ..perturbations import (
    apply_mask,
    sample_coalitions,
    get_body_part_joints,
    DEFAULT_SPATIAL_FEATURES,
)
from ..data import Feeder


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


class VAELightningModule(pl.LightningModule):
    """Lightning module for ManifoldVAE training.
    
    This module handles:
    - Model initialization
    - Training and validation steps
    - Optimizer and scheduler configuration
    - Logging metrics (auto-syncs with wandb)
    
    Args:
        config: Configuration dictionary containing model, training, and data configs.
        train_dataset: Optional training dataset (if None, created from config).
        val_dataset: Optional validation dataset (if None, created from config).
    
    Example:
        >>> config = load_config('configs/vae_ntu60.yaml')
        >>> model = VAELightningModule(config)
        >>> trainer = pl.Trainer(gpus=8, strategy='ddp')
        >>> trainer.fit(model)
    """
    
    def __init__(
        self,
        config: Dict,
        train_dataset: Optional[Feeder] = None,
        val_dataset: Optional[Feeder] = None,
    ):
        super().__init__()
        
        # Save hyperparameters (excluding datasets)
        self.save_hyperparameters(ignore=['train_dataset', 'val_dataset'])
        
        self.config = config
        self.model_config = config['model']
        self.train_config = config['training']
        self.val_config = config['validation']
        self.data_config = config['data']
        
        # **CRITICAL FIX**: In DDP child processes, override config from environment variables
        # This ensures all ranks use the same sweep parameters
        import os
        if 'SWEEP_LATENT_DIM' in os.environ:
            self.model_config['latent_dim'] = int(os.environ['SWEEP_LATENT_DIM'])
        if 'SWEEP_HIDDEN_DIM' in os.environ:
            self.model_config['hidden_dim'] = int(os.environ['SWEEP_HIDDEN_DIM'])
        if 'SWEEP_NUM_COMPONENTS' in os.environ:
            self.model_config['num_components'] = int(os.environ['SWEEP_NUM_COMPONENTS'])
        if 'SWEEP_NUM_GCN_LAYERS' in os.environ:
            self.model_config['num_gcn_layers'] = int(os.environ['SWEEP_NUM_GCN_LAYERS'])
        if 'SWEEP_DROPOUT' in os.environ:
            self.model_config['dropout'] = float(os.environ['SWEEP_DROPOUT'])
        if 'SWEEP_LR' in os.environ:
            self.train_config['lr'] = float(os.environ['SWEEP_LR'])
        if 'SWEEP_BETA' in os.environ:
            self.train_config['beta'] = float(os.environ['SWEEP_BETA'])
        if 'SWEEP_BATCH_SIZE' in os.environ:
            self.train_config['batch_size'] = int(os.environ['SWEEP_BATCH_SIZE'])
            self.val_config['batch_size'] = int(os.environ['SWEEP_BATCH_SIZE'])
        if 'SWEEP_WEIGHT_DECAY' in os.environ:
            self.train_config['weight_decay'] = float(os.environ['SWEEP_WEIGHT_DECAY'])
        
        # Transformer-specific sweep parameters
        if 'SWEEP_NUM_LAYERS' in os.environ:
            self.model_config['num_layers'] = int(os.environ['SWEEP_NUM_LAYERS'])
        if 'SWEEP_NUM_HEADS' in os.environ:
            self.model_config['num_heads'] = int(os.environ['SWEEP_NUM_HEADS'])
        if 'SWEEP_MASKED_ENCODER_TYPE' in os.environ:
            self.model_config['masked_encoder_type'] = os.environ['SWEEP_MASKED_ENCODER_TYPE']
        
        # Create VAE model - support both ST-GCN and Transformer architectures
        model_type = self.model_config.get('type', 'stgcn')
        
        if model_type == 'transformer':
            # Transformer-based VAE (ACTOR-inspired)
            self.vae = TransformerVAE(
                in_channels=self.model_config['in_channels'],
                latent_dim=self.model_config['latent_dim'],
                hidden_dim=self.model_config.get('hidden_dim', 1024),  # FFN size
                num_layers=self.model_config.get('num_layers', 4),
                num_heads=self.model_config.get('num_heads', 4),
                temporal_frames=self.model_config['temporal_frames'],
                num_joints=self.model_config['num_joints'],
                num_persons=self.model_config['num_persons'],
                num_components=self.model_config['num_components'],
                dropout=self.model_config.get('dropout', 0.1),
                masked_encoder_type=self.model_config.get('masked_encoder_type', 'stgcn'),
                activation=self.model_config.get('activation', 'gelu'),
            )
        else:
            # ST-GCN based VAE (original)
            self.vae = ManifoldVAE(
                in_channels=self.model_config['in_channels'],
                latent_dim=self.model_config['latent_dim'],
                hidden_dim=self.model_config['hidden_dim'],
                num_gcn_layers=self.model_config['num_gcn_layers'],
                temporal_frames=self.model_config['temporal_frames'],
                num_joints=self.model_config['num_joints'],
                num_persons=self.model_config['num_persons'],
                num_components=self.model_config['num_components'],
                dropout=self.model_config.get('dropout', 0.0),
            )
        
        # Store datasets
        self._train_dataset = train_dataset
        self._val_dataset = val_dataset
        
        # Training hyperparameters
        self.beta = self.train_config['beta']
        self.num_mse_samples = self.val_config.get('num_mse_samples', 10)
        
        # Metrics
        self.best_val_mse = float('inf')
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through VAE.
        
        Args:
            x: Input skeleton sequence of shape (B, C, T, V, M).
        
        Returns:
            Tuple of (x_recon, mu, log_var).
        """
        return self.vae(x)
    
    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Training step with ACTOR-style temporal masking.
        
        Args:
            batch: Dictionary containing:
                - x: Data tensor (B, C, T, V, M)
                - y: Labels (B,)
                - idx: Indices (B,)
                - mask: Temporal mask (B, T) - True for valid frames
                - lengths: Actual lengths (B,)
            batch_idx: Batch index.
        
        Returns:
            Loss value.
        """
        data = batch['x']
        temporal_mask = batch['mask']  # (B, T) - for valid/padded frames
        B, C, T, V, M = data.shape
        
        # Generate random coalition mask for SHAP (masking body parts)
        coalition_mask = generate_random_coalition(
            B,
            T,
            V,
            M,
            device=data.device,
        )  # (B, T, V, M)
        
        # Apply coalition mask to create x_S (masked input for SHAP)
        x_S = apply_mask(data, coalition_mask, mask_value=-1.0)
        
        # Compute loss with BOTH masks:
        # - coalition_mask goes to masked encoder (for SHAP)
        # - temporal_mask goes to reconstruction loss (for valid frames)
        # Note: forward_with_masked interface works for both ST-GCN and Transformer VAE
        losses = compute_elbo_loss(
            data, x_S, self.vae, 
            coalition_mask=coalition_mask,  # For masked encoder
            temporal_mask=temporal_mask,    # For reconstruction loss
            beta=self.beta,
            return_components=True,
        )
        
        # Log metrics
        self.log('train/loss', losses['loss'], on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('train/recon_loss', losses['recon_loss'], on_step=True, on_epoch=True, sync_dist=True)
        self.log('train/kl_qr', losses['kl_qr'], on_step=True, on_epoch=True, sync_dist=True)
        self.log('train/kl_reg', losses['kl_reg'], on_step=True, on_epoch=True, sync_dist=True)
        
        # Log component percentages for analysis
        total = losses['loss'].item()
        if total > 0:
            self.log('train/recon_pct', 100 * losses['recon_loss'].item() / total, on_step=False, on_epoch=True, sync_dist=True)
            self.log('train/kl_qr_pct', 100 * losses['kl_qr'].item() / total, on_step=False, on_epoch=True, sync_dist=True)
            self.log('train/kl_reg_pct', 100 * (self.beta * losses['kl_reg']).item() / total, on_step=False, on_epoch=True, sync_dist=True)
        
        return losses['loss']
    
    def validation_step(self, batch: dict, batch_idx: int) -> Dict[str, torch.Tensor]:
        """Validation step with ACTOR-style temporal masking.
        
        Args:
            batch: Dictionary containing:
                - x: Data tensor (B, C, T, V, M)
                - y: Labels (B,)
                - idx: Indices (B,)
                - mask: Temporal mask (B, T) - True for valid frames
                - lengths: Actual lengths (B,)
            batch_idx: Batch index.
        
        Returns:
            Dictionary of validation metrics.
        """
        data = batch['x']
        temporal_mask = batch['mask']  # (B, T)
        B, C, T, V, M = data.shape
        
        # Generate coalition mask for validation
        coalition_mask = generate_random_coalition(
            B,
            T,
            V,
            M,
            device=data.device,
        )  # (B, T, V, M)
        x_S = apply_mask(data, coalition_mask, mask_value=-1.0)
        
        # Compute loss with BOTH masks
        losses = compute_elbo_loss(
            data, x_S, self.vae,
            coalition_mask=coalition_mask,  # For masked encoder
            temporal_mask=temporal_mask,    # For reconstruction loss
            beta=self.beta,
            return_components=True,
        )
        
        # Compute MSE metric
        mse = compute_mse_metric(
            self.vae, data, x_S, 
            coalition_mask=coalition_mask,
            temporal_mask=temporal_mask,
            num_samples=self.num_mse_samples,
        )
        
        # Log metrics
        self.log('val/loss', losses['loss'], on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val/recon_loss', losses['recon_loss'], on_step=False, on_epoch=True, sync_dist=True)
        self.log('val/kl_qr', losses['kl_qr'], on_step=False, on_epoch=True, sync_dist=True)
        self.log('val/kl_reg', losses['kl_reg'], on_step=False, on_epoch=True, sync_dist=True)
        self.log('val/mse', mse, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        
        # Log component percentages for analysis  
        total = losses['loss'].item()
        if total > 0:
            self.log('val/recon_pct', 100 * losses['recon_loss'].item() / total, on_step=False, on_epoch=True, sync_dist=True)
            self.log('val/kl_qr_pct', 100 * losses['kl_qr'].item() / total, on_step=False, on_epoch=True, sync_dist=True)
            self.log('val/kl_reg_pct', 100 * (self.beta * losses['kl_reg']).item() / total, on_step=False, on_epoch=True, sync_dist=True)
        
        return {'val_loss': losses['loss'], 'val_mse': mse}
    
    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizer and learning rate scheduler.
        
        Returns:
            Dictionary with optimizer and scheduler configuration.
        """
        optimizer = optim.AdamW(  # Changed from Adam to AdamW (matches ACTOR)
            self.vae.parameters(),
            lr=self.train_config['lr'],
            weight_decay=self.train_config.get('weight_decay', 1e-4),
        )
        
        if self.train_config.get('lr_scheduler', 'cosine') == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.train_config['epochs'],
                eta_min=self.train_config['lr'] * 0.01,
            )
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'epoch',
                    'frequency': 1,
                },
            }
        elif self.train_config.get('lr_scheduler') == 'plateau':
            # ReduceLROnPlateau - reduces LR when validation loss plateaus
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=self.train_config.get('lr_decay_rate', 0.5),
                patience=self.train_config.get('lr_patience', 10),
                min_lr=self.train_config.get('min_lr', 1e-6),
                verbose=True,
            )
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'monitor': 'val/loss',  # Watch validation loss
                    'interval': 'epoch',
                    'frequency': 1,
                },
            }
        else:
            scheduler = optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=self.train_config.get('lr_decay_steps', [100, 150]),
                gamma=self.train_config.get('lr_decay_rate', 0.1),
            )
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'epoch',
                    'frequency': 1,
                },
            }
    
    def train_dataloader(self) -> DataLoader:
        """Create training dataloader with ACTOR-style collation.
        
        Returns:
            Training dataloader.
        """
        from ..data import collate_fn  # Import the new collate function
        
        if self._train_dataset is None:
            self._train_dataset = Feeder(
                data_path=self.data_config['path'],
                split='train',
                window_size=self.data_config['window_size'],
                random_rot=self.data_config.get('random_rot', True),
                p_interval=self.data_config.get('p_interval', [0.5, 1.0]),
                debug=self.data_config.get('debug', False),
            )
        
        return DataLoader(
            self._train_dataset,
            batch_size=self.train_config['batch_size'],
            shuffle=True,
            num_workers=self.train_config.get('num_workers', 4),
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn,  # Use ACTOR-style collation with masking
        )
    
    def val_dataloader(self) -> DataLoader:
        """Create validation dataloader with ACTOR-style collation.
        
        Returns:
            Validation dataloader.
        """
        from ..data import collate_fn  # Import the new collate function
        
        if self._val_dataset is None:
            self._val_dataset = Feeder(
                data_path=self.data_config['path'],
                split='test',
                window_size=self.data_config['window_size'],
                random_rot=False,
                p_interval=[0.95],
                debug=self.data_config.get('debug', False),
            )
        
        return DataLoader(
            self._val_dataset,
            batch_size=self.val_config['batch_size'],
            shuffle=False,
            num_workers=self.train_config.get('num_workers', 4),
            pin_memory=True,
            collate_fn=collate_fn,  # Use ACTOR-style collation with masking
        )
    
    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Add custom data to checkpoint.
        
        Args:
            checkpoint: Checkpoint dictionary.
        """
        checkpoint['best_val_mse'] = self.best_val_mse
        checkpoint['config'] = self.config
    
    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Load custom data from checkpoint.
        
        Args:
            checkpoint: Checkpoint dictionary.
        """
        self.best_val_mse = checkpoint.get('best_val_mse', float('inf'))
