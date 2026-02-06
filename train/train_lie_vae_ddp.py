#!/usr/bin/env python3
"""Distributed training script for Lie VAE using PyTorch Lightning.

This script trains the Lie VAE model across multiple GPUs using DDP (DistributedDataParallel).
It supports automatic mixed precision, gradient clipping, and wandb logging.

Usage:
    # Train on all available GPUs
    python scripts/train_lie_vae_ddp.py --config train_configs/lie_vae_ntu25.yaml
    
    # Train on specific number of GPUs
    python scripts/train_lie_vae_ddp.py --config train_configs/lie_vae_ntu25.yaml --devices 4
    
    # Resume from checkpoint
    python scripts/train_lie_vae_ddp.py --config train_configs/lie_vae_ntu25.yaml --resume work_dir/lie_vae_ntu25/checkpoints/last.ckpt
    
    # Single GPU (for testing)
    python scripts/train_lie_vae_ddp.py --config train_configs/lie_vae_ntu25.yaml --devices 1 --strategy auto
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
)
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy
import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from manifoldshap.models.lie_vae_lightning import LieVAELightningModule
from manifoldshap.callbacks import PerturbationVisualizationCallback


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_callbacks(config: dict, output_dir: Path) -> list:
    """Create Lightning callbacks.
    
    Args:
        config: Configuration dictionary.
        output_dir: Output directory for checkpoints.
    
    Returns:
        List of callbacks.
    """
    callbacks = []
    
    # Model checkpoint callback - save best and periodic checkpoints
    checkpoint_dir = output_dir / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Save best model based on validation MSE
    best_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename='best-{epoch:02d}-{val/mse:.4f}',
        monitor='val/mse',
        mode='min',
        save_top_k=3,
        save_last=True,
        verbose=True,
    )
    callbacks.append(best_checkpoint)
    
    # Learning rate monitor
    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks.append(lr_monitor)
    
    # Early stopping (optional)
    if config['training'].get('early_stopping', False):
        early_stop = EarlyStopping(
            monitor='val/mse',
            patience=config['training'].get('early_stopping_patience', 20),
            mode='min',
            verbose=True,
        )
        callbacks.append(early_stop)
    
    # Perturbation visualization callback
    if config['output'].get('save_visualizations', True):
        viz_callback = PerturbationVisualizationCallback(
            num_sequences=config['output'].get('num_viz_sequences', 2),
            num_frames=config['output'].get('viz_frames', 10),
            perturbations=['right_arm', 'upper_body', 'lower_body'],
            show_masked_input=config['output'].get('show_masked_input', True),
        )
        callbacks.append(viz_callback)
    
    return callbacks


def create_logger(config: dict, use_wandb: bool = True) -> pl.loggers.Logger:
    """Create Lightning logger.
    
    Args:
        config: Configuration dictionary.
        use_wandb: Whether to use wandb logger.
    
    Returns:
        Lightning logger.
    """
    if use_wandb:
        # Initialize wandb logger
        logger = WandbLogger(
            project=config['wandb']['project'],
            entity=config['wandb'].get('entity'),
            name=config['wandb'].get('name', f"lie_vae_ddp_{config['model']['latent_dim']}d"),
            log_model=config['wandb'].get('log_model', False),
            save_dir=config['output']['work_dir'],
        )
        return logger
    else:
        # Use default logger (TensorBoard)
        return True


def main():
    parser = argparse.ArgumentParser(
        description='Train Lie VAE with distributed training (multi-GPU)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        '--config', type=str, required=True,
        help='Path to configuration YAML file'
    )
    parser.add_argument(
        '--devices', type=int, default=-1,
        help='Number of GPUs to use (-1 for all available, default: -1)'
    )
    parser.add_argument(
        '--strategy', type=str, default='ddp',
        choices=['ddp', 'ddp_spawn', 'auto', 'fsdp'],
        help='Distributed training strategy (default: ddp)'
    )
    parser.add_argument(
        '--precision', type=str, default='16-mixed',
        choices=['32', '16-mixed', 'bf16-mixed'],
        help='Training precision (default: 16-mixed for automatic mixed precision)'
    )
    parser.add_argument(
        '--resume', type=str, default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--wandb', action='store_true', default=True,
        help='Enable wandb logging (default: True)'
    )
    parser.add_argument(
        '--no-wandb', action='store_false', dest='wandb',
        help='Disable wandb logging'
    )
    parser.add_argument(
        '--debug', action='store_true',
        help='Enable debug mode (use small dataset)'
    )
    parser.add_argument(
        '--fast-dev-run', action='store_true',
        help='Run 1 train, val, and test batch for debugging'
    )
    
    # Hyperparameter sweep arguments
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--lambda_kld', type=float, default=None, help='Lambda KLD weight')
    parser.add_argument('--tf_ratio', type=float, default=None, help='Teacher forcing ratio')
    parser.add_argument('--latent_dim', type=int, default=None, help='Latent dimension')
    parser.add_argument('--hidden_size', type=int, default=None, help='Hidden size')
    parser.add_argument('--num_components', type=int, default=None, help='Number of mixture components')
    parser.add_argument('--decoder_layers', type=int, default=None, help='Number of decoder layers')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--weight_decay', type=float, default=None, help='Weight decay')
    parser.add_argument('--skip_prob', type=float, default=None, help='Skip probability')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Apply sweep parameters from command-line args
    # These override the base config for wandb sweeps
    if args.lr is not None:
        config['training']['lr'] = args.lr
        os.environ['SWEEP_LR'] = str(args.lr)
    if args.lambda_kld is not None:
        config['training']['lambda_kld'] = args.lambda_kld
        os.environ['SWEEP_LAMBDA_KLD'] = str(args.lambda_kld)
    if args.tf_ratio is not None:
        config['training']['tf_ratio'] = args.tf_ratio
        os.environ['SWEEP_TF_RATIO'] = str(args.tf_ratio)
    if args.latent_dim is not None:
        config['model']['latent_dim'] = args.latent_dim
        os.environ['SWEEP_LATENT_DIM'] = str(args.latent_dim)
    if args.hidden_size is not None:
        config['model']['hidden_size'] = args.hidden_size
        os.environ['SWEEP_HIDDEN_SIZE'] = str(args.hidden_size)
    if args.num_components is not None:
        config['model']['num_components'] = args.num_components
        os.environ['SWEEP_NUM_COMPONENTS'] = str(args.num_components)
    if args.decoder_layers is not None:
        config['model']['decoder_layers'] = args.decoder_layers
        os.environ['SWEEP_DECODER_LAYERS'] = str(args.decoder_layers)
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
        config['training']['val_batch_size'] = args.batch_size
        os.environ['SWEEP_BATCH_SIZE'] = str(args.batch_size)
    if args.weight_decay is not None:
        config['training']['weight_decay'] = args.weight_decay
        os.environ['SWEEP_WEIGHT_DECAY'] = str(args.weight_decay)
    if args.skip_prob is not None:
        config['training']['skip_prob'] = args.skip_prob
        os.environ['SWEEP_SKIP_PROB'] = str(args.skip_prob)
    
    # Debug mode
    if args.debug:
        config['data']['debug'] = True
    
    # Create output directory
    output_dir = Path(config['output']['work_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create Lightning module
    model = LieVAELightningModule(config)
    
    # Create callbacks
    callbacks = create_callbacks(config, output_dir)
    
    # Create logger
    logger = create_logger(config, use_wandb=args.wandb)
    
    # Configure strategy
    if args.strategy == 'ddp' and args.devices != 1:
        strategy = DDPStrategy(
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
        )
    elif args.strategy == 'fsdp':
        from pytorch_lightning.strategies import FSDPStrategy
        strategy = FSDPStrategy(
            auto_wrap_policy={torch.nn.GRU, torch.nn.Linear},
        )
    else:
        strategy = args.strategy
    
    # Create trainer
    trainer = pl.Trainer(
        max_epochs=config['training']['epochs'],
        devices=args.devices,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        strategy=strategy,
        precision=args.precision,
        callbacks=callbacks,
        logger=logger,
        gradient_clip_val=1.0,  # Gradient clipping
        log_every_n_steps=config['wandb'].get('log_interval', 100),
        enable_progress_bar=True,
        enable_model_summary=True,
        deterministic=False,  # Set to True for reproducibility
        fast_dev_run=args.fast_dev_run,
        # Checkpointing
        enable_checkpointing=True,
        # Validation
        check_val_every_n_epoch=1,
        num_sanity_val_steps=2,
    )
    
    # Print configuration
    print("=" * 80)
    print("Lie VAE Distributed Training")
    print("=" * 80)
    print(f"Devices: {args.devices} {'GPU(s)' if torch.cuda.is_available() else 'CPU(s)'}")
    print(f"Strategy: {args.strategy}")
    print(f"Precision: {args.precision}")
    print(f"Batch size: {config['training']['batch_size']}")
    print(f"Learning rate: {config['training']['lr']}")
    print(f"Latent dim: {config['model']['latent_dim']}")
    print(f"Hidden size: {config['model']['hidden_size']}")
    print(f"Lambda KLD: {config['training']['lambda_kld']}")
    print(f"Teacher forcing: {config['training']['tf_ratio']}")
    print(f"Output dir: {output_dir}")
    print("=" * 80)
    
    # Train
    trainer.fit(
        model,
        ckpt_path=args.resume if args.resume else None,
    )
    
    print("\nTraining complete!")
    print(f"Best model saved to: {output_dir / 'checkpoints'}")
    
    # Print best metrics
    if hasattr(trainer, 'checkpoint_callback') and trainer.checkpoint_callback:
        if hasattr(trainer.checkpoint_callback, 'best_model_path'):
            print(f"Best checkpoint: {trainer.checkpoint_callback.best_model_path}")
        if hasattr(trainer.checkpoint_callback, 'best_model_score') and trainer.checkpoint_callback.best_model_score is not None:
            print(f"Best val/mse: {trainer.checkpoint_callback.best_model_score:.4f}")


if __name__ == '__main__':
    main()
