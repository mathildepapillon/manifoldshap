#!/usr/bin/env python3
"""Standalone script to visualize NTU-25 skeleton sequences.

This script loads validation sequences from the NTU dataset and generates
3D skeleton visualizations. Useful for testing visualization layout and
debugging skeleton structure.

Usage:
    python scripts/visualize_sequences.py --config train_configs/lie_vae_ntu25.yaml --num_sequences 5
"""

import argparse
import os
import sys
from pathlib import Path
import random

import numpy as np
import yaml
import torch

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from manifoldshap.loaders import NTU25LieDataset
from manifoldshap.visualization import plot_sequence_comparison, get_action_name


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='Visualize NTU-25 skeleton sequences')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--num_sequences', type=int, default=5, help='Number of sequences to visualize')
    parser.add_argument('--output_dir', type=str, default='./visualizations_test', help='Output directory')
    parser.add_argument('--num_frames', type=int, default=10, help='Number of frames per sequence')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'test'], help='Dataset split')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Load config
    config = load_config(args.config)
    data_config = config['data']
    
    print(f"Loading {args.split} dataset from: {data_config['path']}")
    
    # Create dataset
    # Note: Dataset automatically detects actual motion length (excluding padding zeros)
    # and samples from valid motion region only
    dataset = NTU25LieDataset(
        data_path=data_config['path'],
        split=args.split,
        motion_length=data_config['motion_length'],
        random_rot=False,  # No augmentation for visualization
        p_interval=[1.0, 1.0],  # Full sequence
        debug=data_config.get('debug', False),
        do_offset=data_config.get('do_offset', True),
    )
    
    print(f"Dataset size: {len(dataset)} samples")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Saving visualizations to: {output_dir}")
    
    # Sample random sequences
    num_sequences = min(args.num_sequences, len(dataset))
    sample_indices = random.sample(range(len(dataset)), num_sequences)
    
    print(f"\nVisualizing {num_sequences} sequences...")
    
    for i, idx in enumerate(sample_indices):
        sample = dataset[idx]
        sequence = sample['x']  # (T, 75)
        label = sample['y']
        action_name = get_action_name(label)
        
        print(f"  Sequence {i+1}/{num_sequences}: idx={idx}, action={label} ({action_name}), shape={sequence.shape}")
        
        # For standalone visualization, we just show the input sequence twice
        # (in actual training, the second row would be the reconstruction)
        save_path = output_dir / f"sequence_{i+1}_idx{idx}_action{label}.png"
        
        # Plot comparison (input vs input for testing purposes)
        plot_sequence_comparison(
            input_seq=sequence,
            recon_seq=sequence,  # Use same sequence for both rows in test mode
            num_frames=args.num_frames,
            save_path=str(save_path),
            figsize=(20, 6),  # Increased height for 3 rows
            elev=15,
            azim=45,
            show=False,
            action_label=action_name,
        )
    
    print(f"\n✓ Successfully saved {num_sequences} visualizations to {output_dir}")
    print(f"\nTo view the visualizations:")
    print(f"  ls {output_dir}")
    
    # Print skeleton info
    if 'skeleton' in config:
        print(f"\nSkeleton info:")
        print(f"  - Number of joints: {len(config['skeleton']['joints'])}")
        print(f"  - Number of action classes: {config['skeleton']['num_classes']}")


if __name__ == '__main__':
    main()
