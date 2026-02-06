"""PyTorch Lightning module for Lie VAE training with multi-GPU support.

This module wraps the Lie VAE model in a Lightning module for easy
distributed training across multiple GPUs with DDP.
"""

from typing import Dict, Optional, Any
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pytorch_lightning as pl

from .lie_vae import LieVAE
# from ..data import (
#     NTU25LieDataset,
#     ntu25_lie_collate_fn,
#     NTU120LieDataset,
#     ntu120_lie_collate_fn,
# )
from ..losses.elbo import kl_gaussian_mixture


class LieVAELightningModule(pl.LightningModule):
    """Lightning module for Lie VAE training.
    
    This module handles:
    - Lie VAE model initialization
    - Recurrent training with teacher forcing
    - Training and validation steps
    - Optimizer and scheduler configuration
    - Logging metrics (auto-syncs with wandb)
    
    Args:
        config: Configuration dictionary containing model, training, and data configs.
        train_dataset: Optional training dataset (if None, created from config).
        val_dataset: Optional validation dataset (if None, created from config).
    
    Example:
        >>> config = load_config('train_configs/lie_vae_ntu25.yaml')
        >>> model = LieVAELightningModule(config)
        >>> trainer = pl.Trainer(devices=8, strategy='ddp')
        >>> trainer.fit(model)
    """
    
    def __init__(
        self,
        config: Dict,
        train_dataset: Optional[Any] = None,
        val_dataset: Optional[Any] = None,
    ):
        super().__init__()
        
        # Save hyperparameters (excluding datasets)
        self.save_hyperparameters(ignore=['train_dataset', 'val_dataset'])
        
        self.config = config
        self.model_config = config['model']
        self.train_config = config['training']
        self.data_config = config['data']
        
        # Apply sweep parameters from environment variables (for DDP child processes)
        import os
        if 'SWEEP_LATENT_DIM' in os.environ:
            self.model_config['latent_dim'] = int(os.environ['SWEEP_LATENT_DIM'])
        if 'SWEEP_HIDDEN_SIZE' in os.environ:
            self.model_config['hidden_size'] = int(os.environ['SWEEP_HIDDEN_SIZE'])
        if 'SWEEP_NUM_COMPONENTS' in os.environ:
            self.model_config['num_components'] = int(os.environ['SWEEP_NUM_COMPONENTS'])
        if 'SWEEP_DECODER_LAYERS' in os.environ:
            self.model_config['decoder_layers'] = int(os.environ['SWEEP_DECODER_LAYERS'])
        if 'SWEEP_LR' in os.environ:
            self.train_config['lr'] = float(os.environ['SWEEP_LR'])
        if 'SWEEP_LAMBDA_KLD' in os.environ:
            self.train_config['lambda_kld'] = float(os.environ['SWEEP_LAMBDA_KLD'])
        if 'SWEEP_TF_RATIO' in os.environ:
            self.train_config['tf_ratio'] = float(os.environ['SWEEP_TF_RATIO'])
        if 'SWEEP_BATCH_SIZE' in os.environ:
            self.train_config['batch_size'] = int(os.environ['SWEEP_BATCH_SIZE'])
        if 'SWEEP_WEIGHT_DECAY' in os.environ:
            self.train_config['weight_decay'] = float(os.environ['SWEEP_WEIGHT_DECAY'])
        if 'SWEEP_SKIP_PROB' in os.environ:
            self.train_config['skip_prob'] = float(os.environ['SWEEP_SKIP_PROB'])
        
        # Create Lie VAE model
        # Note: batch_size is handled by Lightning's dataloaders
        # Use CPU initially - Lightning will move to correct device
        init_device = torch.device('cpu')
        self.vae = LieVAE(
            pose_dim=self.model_config['input_size'],
            latent_dim=self.model_config['latent_dim'],
            hidden_size=self.model_config['hidden_size'],
            num_actions=self.model_config['num_actions'],
            batch_size=self.train_config['batch_size'],  # Will be overridden by actual batch
            device=init_device,
            prior_layers=self.model_config.get('prior_layers', 1),
            posterior_layers=self.model_config.get('posterior_layers', 1),
            decoder_layers=self.model_config.get('decoder_layers', 2),
            num_components=self.model_config.get('num_components', 2),
            use_lie=self.model_config.get('use_lie', True),
            time_counter=self.model_config.get('time_counter', True),
        )
        
        # Loss criterion
        self.recon_criterion = nn.MSELoss()
        
        # KL divergence regularization
        self.use_kl_qr = self.train_config.get('use_kl_qr', True)  # Enable by default
        self.lambda_kl_qr = self.train_config.get('lambda_kl_qr', 0.01)  # Weight for KL regularization
        self.kl_qr_mask_ratio = self.train_config.get('kl_qr_mask_ratio', 0.3)  # 30% masking
        
        # Backward compatibility
        self.log_kl_qr = self.train_config.get('log_kl_qr', self.use_kl_qr)
        
        # Store datasets
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
    
    def forward(self, batch: Dict) -> Dict:
        """Forward pass through Lie VAE.
        
        Args:
            batch: Batch dictionary containing 'x', 'y', 'y_onehot'.
        
        Returns:
            Dictionary containing losses and predictions.
        """
        return self._recurrent_forward(batch, is_training=True)
    
    def _recurrent_forward(self, batch: Dict, is_training: bool = True) -> Dict:
        """Recurrent forward pass with teacher forcing.
        
        Args:
            batch: Batch dictionary.
            is_training: Whether in training mode (enables teacher forcing).
        
        Returns:
            Dictionary with losses and metrics.
        """
        data = batch['x']  # (B, T, D)
        cate_one_hot = batch['y_onehot']  # (B, num_actions)
        
        B, T, pose_dim = data.shape
        motion_length = T
        
        # Ensure VAE is on correct device
        self.vae.device = self.device
        self.vae.prior_net.device = self.device
        self.vae.posterior_net.device = self.device
        self.vae.decoder.device = self.device
        self.vae.masked_encoder.device = self.device
        
        # Initialize hidden states
        self.vae.init_hidden(num_samples=B)
        
        # Initial prior is zero vector
        prior_vec = torch.zeros((B, pose_dim), device=self.device, requires_grad=False)
        
        # Teacher forcing (only during training)
        if is_training:
            teacher_force = random.random() < self.train_config.get('tf_ratio', 0.6)
        else:
            teacher_force = False  # No teacher forcing during validation
        
        # Loss accumulators
        mse_loss = 0.0
        kld_loss = 0.0
        kl_qr_loss = 0.0
        opt_step_cnt = 0
        kl_qr_cnt = 0
        
        # Generate per-sample masking strategies for KL regularization (before timestep loop)
        batch_masks = None
        if self.use_kl_qr and is_training:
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
            masks_list = []
            for b in range(B):
                strategy = batch_strategies[b]
                
                if strategy == 'random':
                    # Random per-joint masking (keep mask_ratio)
                    mask_sample = torch.rand(pose_dim // 3, device=self.device) > self.kl_qr_mask_ratio
                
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
                        # Fallback to random if body part not found
                        joints = []
                    
                    # Create spatial mask (True = kept, False = masked)
                    spatial_mask = torch.ones(pose_dim // 3, dtype=torch.bool, device=self.device)
                    for j in joints:
                        if j < pose_dim // 3:
                            spatial_mask[j] = False  # Mask this joint
                    
                    mask_sample = ('spatiotemporal', spatial_mask, temporal_half)
                
                else:
                    # Spatial body part masking
                    try:
                        joints = get_body_part_joints(strategy, dataset='h36m')
                    except:
                        # Fallback to random if body part not found
                        joints = []
                    
                    # Create mask (True = kept, False = masked)
                    mask_sample = torch.ones(pose_dim // 3, dtype=torch.bool, device=self.device)
                    for j in joints:
                        if j < pose_dim // 3:
                            mask_sample[j] = False
                
                masks_list.append(mask_sample)
            
            batch_masks = masks_list  # Store for use in timestep loop
        
        # Sequential timestep processing
        for t in range(motion_length):
            # Build condition vector
            condition_vec = cate_one_hot
            
            if self.model_config.get('time_counter', True):
                time_counter = t / (motion_length - 1) if motion_length > 1 else 0.0
                time_counter_vec = torch.full((B, 1), time_counter, device=self.device, requires_grad=False)
                condition_vec = torch.cat([cate_one_hot, time_counter_vec], dim=1)
            
            # Prior input: [prior_vec, condition]
            h_prior = torch.cat([prior_vec, condition_vec], dim=1)
            
            # Posterior input: [ground_truth[t], condition]
            h_posterior = torch.cat([data[:, t], condition_vec], dim=1)
            
            # Forward through networks
            z_t, mu, logvar, _ = self.vae.posterior_net(h_posterior)
            _, mu_p, logvar_p, _ = self.vae.prior_net(h_prior)
            
            # Decoder input: [prior_vec, condition, z_t]
            h_decoder = torch.cat([h_prior, z_t], dim=1)
            x_pred, _ = self.vae.decoder(h_decoder)
            
            # Compute KL divergence between encoder and masked encoder (for regularization)
            if self.use_kl_qr and is_training and batch_masks is not None:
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
                                temporal_mask_active = (t < motion_length // 3)
                            elif strategy == 'second_third':
                                temporal_mask_active = (motion_length // 3 <= t < 2 * motion_length // 3)
                            else:  # third_third
                                temporal_mask_active = (t >= 2 * motion_length // 3)
                            # For temporal-only, keep all joints
                            mask_sample = torch.ones(pose_dim // 3, dtype=torch.bool, device=self.device)
                        
                        elif mask_info[0] == 'spatiotemporal':
                            # Spatiotemporal: (spatial_mask, temporal_half)
                            spatial_mask = mask_info[1]
                            temporal_half = mask_info[2]
                            if temporal_half == 'first_half':
                                temporal_mask_active = (t < motion_length // 2)
                            else:  # second_half
                                temporal_mask_active = (t >= motion_length // 2)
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
                weights_r, mus_r, logvars_r = self.vae.masked_encoder(h_masked)
                
                # Compute KL divergence
                kl_qr = kl_gaussian_mixture(
                    mu, logvar,
                    weights_r, mus_r, logvars_r,
                    reduction='mean'
                )
                kl_qr_loss += kl_qr
                kl_qr_cnt += 1
            
            # Skip with probability (for training stability)
            is_skip = is_training and (random.random() < self.train_config.get('skip_prob', 0.0))
            
            if not is_skip:
                opt_step_cnt += 1
                # Reconstruction loss
                mse_loss += self.recon_criterion(x_pred, data[:, t])
                # KL divergence
                kld_loss += self._kl_criterion(mu, logvar, mu_p, logvar_p, B)
            
            # Teacher forcing or autoregressive
            if teacher_force and is_training:
                prior_vec = data[:, t]  # Use ground truth
            else:
                prior_vec = x_pred  # Use prediction
        
        # Average losses
        if opt_step_cnt > 0:
            mse_loss = mse_loss / opt_step_cnt
            kld_loss = kld_loss / opt_step_cnt
        else:
            mse_loss = torch.tensor(0.0, device=self.device)
            kld_loss = torch.tensor(0.0, device=self.device)
        
        if kl_qr_cnt > 0:
            kl_qr_loss = kl_qr_loss / kl_qr_cnt
        else:
            kl_qr_loss = torch.tensor(0.0, device=self.device)
        
        # Compute total loss with KL regularization
        lambda_kld = self.train_config.get('lambda_kld', 0.01)
        total_loss = mse_loss + lambda_kld * kld_loss
        
        # Add KL regularization term if enabled
        if self.use_kl_qr and kl_qr_cnt > 0:
            total_loss = total_loss + self.lambda_kl_qr * kl_qr_loss
        
        result = {
            'loss': total_loss,
            'mse': mse_loss,
            'kld': kld_loss,
            'kl_qr': kl_qr_loss,  # Always include for monitoring
        }
        
        return result
    
    def _kl_criterion(
        self,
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
    
    def training_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        """Training step.
        
        Args:
            batch: Batch dictionary.
            batch_idx: Batch index.
        
        Returns:
            Loss tensor.
        """
        outputs = self._recurrent_forward(batch, is_training=True)
        
        # Log metrics
        self.log('train/loss', outputs['loss'], on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('train/mse', outputs['mse'], on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('train/kld', outputs['kld'], on_step=True, on_epoch=True, sync_dist=True)
        self.log('train/kl_qr', outputs['kl_qr'], on_step=True, on_epoch=True, sync_dist=True)
        
        return outputs['loss']
    
    def validation_step(self, batch: Dict, batch_idx: int) -> Dict:
        """Validation step.
        
        Args:
            batch: Batch dictionary.
            batch_idx: Batch index.
        
        Returns:
            Dictionary of metrics.
        """
        outputs = self._recurrent_forward(batch, is_training=False)
        
        # Log metrics
        self.log('val/loss', outputs['loss'], on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val/mse', outputs['mse'], on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val/kld', outputs['kld'], on_epoch=True, sync_dist=True)
        self.log('val/kl_qr', outputs['kl_qr'], on_epoch=True, sync_dist=True)
        
        return outputs
    
    def configure_optimizers(self):
        """Configure optimizer and scheduler."""
        lr = self.train_config.get('lr', 0.0002)
        weight_decay = self.train_config.get('weight_decay', 0.00001)
        
        optimizer = optim.Adam(
            self.vae.parameters(),
            lr=lr,
            betas=(0.9, 0.999),
            weight_decay=weight_decay,
        )
        
        # Optional scheduler
        if self.train_config.get('use_scheduler', False):
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.trainer.max_epochs,
                eta_min=lr * 0.01,
            )
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'epoch',
                },
            }
        
        return optimizer
    
    def _detect_dataset_type(self) -> str:
        """Detect dataset type from config."""
        num_actions = self.model_config.get('num_actions', 60)
        input_size = self.model_config.get('input_size', 75)
        data_path = self.data_config.get('path', '').lower()
        
        if '3dpw' in data_path:
            return '3dpw'
        if 'h36m' in data_path:
            return 'h36m'
        if 'ntu120' in data_path:
            return 'ntu120'
        if 'ntu' in data_path:
            return 'ntu25'
        
        # By dimensions
        if input_size == 69 and num_actions == 1:
            return '3dpw'
        elif input_size == 66 and num_actions == 15:
            return 'h36m'
        elif input_size == 75 and num_actions == 120:
            return 'ntu120'
        else:
            return 'ntu25'
    
    def _get_dataset_class_and_collate(self):
        """Get dataset class and collate function based on config.
        
        Supports both native NTU datasets and GGMotion wrapper for H36M/3DPW/CMU.
        """
        dataset_type = self._detect_dataset_type()
        
        # Check if using GGMotion wrapper
        use_ggmotion_wrapper = self.data_config.get('use_ggmotion_wrapper', False)
        
        if use_ggmotion_wrapper:
            # Use GGMotion wrapper - import the collate function
            from ..data import ggmotion_input_collate_fn
            return None, ggmotion_input_collate_fn  # None means we'll create dataset differently
        elif dataset_type == 'ntu120':
            return NTU120LieDataset, ntu120_lie_collate_fn
        else:  # ntu25
            return NTU25LieDataset, ntu25_lie_collate_fn
    
    def _create_dataset_kwargs(self, split: str):
        """Create dataset kwargs from config, filtering for valid parameters."""
        dataset_class, _ = self._get_dataset_class_and_collate()
        
        import inspect
        sig = inspect.signature(dataset_class.__init__)
        valid_params = set(sig.parameters.keys()) - {'self'}
        
        kwargs = {
            'data_path': self.data_config['path'],
            'split': split,
            'motion_length': self.data_config['motion_length'],
            'debug': self.data_config.get('debug', False),
        }
        
        # Add optional parameters if valid for this dataset
        param_map = {
            'num_joints': 'num_joints',
            'scale': 'scale',
            'sample_rate': 'sample_rate',
            'random_rot': 'random_rot',
            'p_interval': 'p_interval',
            'do_offset': 'do_offset',
        }
        
        for config_key, param_name in param_map.items():
            if config_key in self.data_config and param_name in valid_params:
                kwargs[param_name] = self.data_config[config_key]
        
        return kwargs
    
    def _create_ggmotion_dataset(self, split: str):
        """Create GGMotion wrapper dataset for H36M, 3DPW, or CMU.
        
        Args:
            split: Dataset split ('train', 'test', 'validation')
        
        Returns:
            GGMotion dataset instance
        """
        from ..data import (
            create_h36m_lie_dataset,
            create_3dpw_lie_dataset,
            create_cmu_lie_dataset,
        )
        
        dataset_type = self._detect_dataset_type()
        ggmotion_config = self.data_config.get('ggmotion', {})
        
        # Determine if this is training or validation
        is_training = (split == 'train')
        aug = self.data_config.get('aug', True) if is_training else False
        
        # Create dataset based on type
        if dataset_type == 'h36m':
            dataset = create_h36m_lie_dataset(
                data_path=self.data_config['path'],
                split=split,
                **ggmotion_config,
                aug=aug,
            )
        elif dataset_type == '3dpw':
            dataset = create_3dpw_lie_dataset(
                data_path=self.data_config['path'],
                split=split,
                **ggmotion_config,
                aug=aug,
            )
        elif dataset_type == 'cmu':
            dataset = create_cmu_lie_dataset(
                data_path=self.data_config['path'],
                split=split if split != 'validation' else 'test',  # CMU doesn't have validation
                **ggmotion_config,
                aug=aug,
            )
        else:
            raise ValueError(f"Unknown dataset type for GGMotion wrapper: {dataset_type}")
        
        return dataset
    
    def train_dataloader(self) -> DataLoader:
        """Create training dataloader."""
        if self.train_dataset is None:
            dataset_class, collate_fn = self._get_dataset_class_and_collate()
            
            # Check if using GGMotion wrapper
            if dataset_class is None:
                # Create GGMotion dataset
                self.train_dataset = self._create_ggmotion_dataset('train')
            else:
                # Create native dataset
                dataset_kwargs = self._create_dataset_kwargs('train')
                self.train_dataset = dataset_class(**dataset_kwargs)
            
            self._train_collate_fn = collate_fn
        else:
            _, collate_fn = self._get_dataset_class_and_collate()
            self._train_collate_fn = collate_fn
        
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_config['batch_size'],
            shuffle=True,
            num_workers=self.train_config.get('num_workers', 4),
            drop_last=True,
            collate_fn=self._train_collate_fn,
            pin_memory=True,
        )
    
    def val_dataloader(self) -> DataLoader:
        """Create validation dataloader."""
        if self.val_dataset is None:
            dataset_class, collate_fn = self._get_dataset_class_and_collate()
            
            # Get validation split name
            val_split = self.config.get('validation', {}).get('split', 'test')
            
            # Check if using GGMotion wrapper
            if dataset_class is None:
                # Create GGMotion dataset
                self.val_dataset = self._create_ggmotion_dataset(val_split)
            else:
                # Create native dataset
                dataset_kwargs = self._create_dataset_kwargs(val_split)
                # Override for validation
                dataset_kwargs['random_rot'] = False
                dataset_kwargs['p_interval'] = [1.0, 1.0]
                self.val_dataset = dataset_class(**dataset_kwargs)
            
            self._val_collate_fn = collate_fn
        else:
            _, collate_fn = self._get_dataset_class_and_collate()
            self._val_collate_fn = collate_fn
        
        return DataLoader(
            self.val_dataset,
            batch_size=self.train_config.get('val_batch_size', self.train_config['batch_size']),
            shuffle=False,
            num_workers=self.train_config.get('num_workers', 4),
            drop_last=False,
            collate_fn=self._val_collate_fn,
            pin_memory=True,
        )
