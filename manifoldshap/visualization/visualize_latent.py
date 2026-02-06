#!/usr/bin/env python3
"""Visualize VAE latent space for full and perturbed sequences.

This script generates PCA projections of latent codes, comparing full
sequences with various perturbation types (body parts, temporal).

Usage:
    python scripts/visualize_latent.py --checkpoint path/to/model.pt --config configs/vae_ntu60.yaml
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from manifoldshap.data.feeder_ntu import Feeder
from manifoldshap.models import ManifoldVAE
from manifoldshap.perturbations import (
    spatial_mask,
    temporal_mask,
    apply_mask,
    get_body_part_joints,
    DEFAULT_SPATIAL_FEATURES,
)

# Optional wandb import
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_model(checkpoint_path: str, config: dict, device: torch.device) -> ManifoldVAE:
    """Load trained VAE model from checkpoint."""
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
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model


def get_perturbation_configs() -> List[Dict]:
    """Get list of perturbation configurations to visualize."""
    return [
        {'name': 'full', 'type': 'none'},
        # Body part perturbations
        {'name': 'left_arm_masked', 'type': 'spatial', 'parts': ['left_arm'], 'keep': False},
        {'name': 'right_arm_masked', 'type': 'spatial', 'parts': ['right_arm'], 'keep': False},
        {'name': 'arms_masked', 'type': 'spatial', 'parts': ['left_arm', 'right_arm'], 'keep': False},
        {'name': 'legs_masked', 'type': 'spatial', 'parts': ['left_leg', 'right_leg'], 'keep': False},
        # Temporal perturbations
        {'name': 'first_half_only', 'type': 'temporal', 'strategy': 'first_half'},
        {'name': 'last_half_only', 'type': 'temporal', 'strategy': 'last_half'},
    ]


@torch.no_grad()
def extract_latent_codes(
    model: ManifoldVAE,
    dataloader: DataLoader,
    perturbation_configs: List[Dict],
    device: torch.device,
    max_samples: int = 1000,
) -> Dict:
    """Extract latent codes for full and perturbed sequences.
    
    Returns:
        Dictionary with latent codes, labels, and perturbation types.
    """
    all_codes = []
    all_labels = []
    all_perturbations = []
    
    samples_collected = 0
    model_config = {
        'temporal_frames': 64,
        'num_joints': 25,
        'num_persons': 2,
    }
    
    for data, label, _ in tqdm(dataloader, desc='Extracting latent codes'):
        if samples_collected >= max_samples:
            break
        
        data = data.float().to(device)
        B = data.shape[0]
        
        for config in perturbation_configs:
            if config['type'] == 'none':
                # Full sequence - use standard encoder
                mu, _ = model.encoder(data)
                all_codes.append(mu.cpu().numpy())
            
            elif config['type'] == 'spatial':
                # Spatial perturbation - use masked encoder
                mask = spatial_mask(
                    B, model_config['temporal_frames'],
                    model_config['num_joints'], model_config['num_persons'],
                    body_parts=config['parts'],
                    keep=config.get('keep', False),
                    device=device,
                )
                x_masked = apply_mask(data, mask, mask_value=-1.0)
                z = model.masked_encoder.sample(x_masked, mask)
                all_codes.append(z.cpu().numpy())
            
            elif config['type'] == 'temporal':
                # Temporal perturbation - use masked encoder
                mask = temporal_mask(
                    B, model_config['temporal_frames'],
                    model_config['num_joints'], model_config['num_persons'],
                    strategy=config['strategy'],
                    device=device,
                )
                x_masked = apply_mask(data, mask, mask_value=-1.0)
                z = model.masked_encoder.sample(x_masked, mask)
                all_codes.append(z.cpu().numpy())
            
            all_labels.extend(label.numpy().tolist())
            all_perturbations.extend([config['name']] * B)
        
        samples_collected += B
    
    return {
        'codes': np.vstack(all_codes),
        'labels': np.array(all_labels),
        'perturbations': np.array(all_perturbations),
    }


def visualize_pca(
    data: Dict,
    output_dir: Path,
    title_suffix: str = '',
):
    """Create PCA visualizations of latent space."""
    codes = data['codes']
    labels = data['labels']
    perturbations = data['perturbations']
    
    # Fit PCA
    pca = PCA(n_components=2)
    embedding = pca.fit_transform(codes)
    
    explained_var = pca.explained_variance_ratio_
    print(f'PCA explained variance: {explained_var[0]:.3f}, {explained_var[1]:.3f}')
    
    # 1. Interactive plot with plotly (colored by perturbation)
    fig = px.scatter(
        x=embedding[:, 0],
        y=embedding[:, 1],
        color=perturbations,
        title=f'VAE Latent Space: Full vs Perturbed Sequences{title_suffix}',
        labels={'x': f'PC1 ({explained_var[0]:.1%})', 
                'y': f'PC2 ({explained_var[1]:.1%})'},
        opacity=0.6,
    )
    fig.update_layout(
        legend_title='Perturbation Type',
        width=900,
        height=700,
    )
    fig.write_html(output_dir / 'latent_space.html')
    print(f'Saved: {output_dir / "latent_space.html"}')
    
    # 2. Static plot colored by action class
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        embedding[:, 0], embedding[:, 1],
        c=labels, cmap='tab20', alpha=0.5, s=10
    )
    plt.colorbar(scatter, label='Action Class')
    plt.xlabel(f'PC1 ({explained_var[0]:.1%})')
    plt.ylabel(f'PC2 ({explained_var[1]:.1%})')
    plt.title(f'Latent Space by Action Class{title_suffix}')
    plt.tight_layout()
    plt.savefig(output_dir / 'latent_by_action.png', dpi=150)
    plt.close()
    print(f'Saved: {output_dir / "latent_by_action.png"}')
    
    # 3. Static plot colored by perturbation
    plt.figure(figsize=(12, 8))
    unique_perts = np.unique(perturbations)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_perts)))
    
    for i, pert in enumerate(unique_perts):
        mask = perturbations == pert
        plt.scatter(
            embedding[mask, 0], embedding[mask, 1],
            c=[colors[i]], label=pert, alpha=0.5, s=10
        )
    
    plt.xlabel(f'PC1 ({explained_var[0]:.1%})')
    plt.ylabel(f'PC2 ({explained_var[1]:.1%})')
    plt.title(f'Latent Space by Perturbation Type{title_suffix}')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(output_dir / 'latent_by_perturbation.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_dir / "latent_by_perturbation.png"}')
    
    # 4. Perturbation drift analysis
    analyze_perturbation_drift(embedding, perturbations, output_dir)
    
    return embedding, pca


def analyze_perturbation_drift(
    embedding: np.ndarray,
    perturbations: np.ndarray,
    output_dir: Path,
):
    """Analyze how perturbations affect latent representations."""
    unique_perts = np.unique(perturbations)
    
    # Compute centroid for each perturbation type
    centroids = {}
    for pert in unique_perts:
        mask = perturbations == pert
        centroids[pert] = embedding[mask].mean(axis=0)
    
    # Compute drift from full sequence centroid
    full_centroid = centroids.get('full', embedding[perturbations == 'full'].mean(axis=0))
    
    drifts = {}
    for pert, centroid in centroids.items():
        if pert != 'full':
            drift = np.linalg.norm(centroid - full_centroid)
            drifts[pert] = drift
    
    # Plot drift analysis
    plt.figure(figsize=(10, 6))
    pert_names = list(drifts.keys())
    drift_values = [drifts[p] for p in pert_names]
    
    plt.barh(pert_names, drift_values, color='steelblue')
    plt.xlabel('Euclidean Distance from Full Sequence Centroid')
    plt.title('Perturbation Drift in Latent Space')
    plt.tight_layout()
    plt.savefig(output_dir / 'perturbation_drift.png', dpi=150)
    plt.close()
    print(f'Saved: {output_dir / "perturbation_drift.png"}')
    
    # Print drift values
    print('\nPerturbation Drift Analysis:')
    for pert, drift in sorted(drifts.items(), key=lambda x: -x[1]):
        print(f'  {pert}: {drift:.4f}')


def main():
    parser = argparse.ArgumentParser(description='Visualize VAE latent space')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--output', type=str, default='./visualizations', help='Output directory')
    parser.add_argument('--device', type=int, default=0, help='GPU device ID')
    parser.add_argument('--max-samples', type=int, default=500, help='Max samples to visualize')
    parser.add_argument('--wandb', action='store_true', help='Log to wandb')
    args = parser.parse_args()
    
    # Setup
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load config and model
    config = load_config(args.config)
    model = load_model(args.checkpoint, config, device)
    print('Model loaded successfully')
    
    # Create dataloader
    dataset = Feeder(
        data_path=config['data']['path'],
        split='test',
        window_size=config['data']['window_size'],
        random_rot=False,
        p_interval=[0.95],
    )
    
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # Get perturbation configs
    perturbation_configs = get_perturbation_configs()
    
    # Extract latent codes
    data = extract_latent_codes(
        model, dataloader, perturbation_configs,
        device, max_samples=args.max_samples
    )
    print(f'Extracted {len(data["codes"])} latent codes')
    
    # Create visualizations
    embedding, pca = visualize_pca(data, output_dir)
    
    # Log to wandb if requested
    if args.wandb and WANDB_AVAILABLE:
        wandb.init(project='manifoldshap', job_type='visualization')
        wandb.log({
            'latent_space': wandb.Html(str(output_dir / 'latent_space.html')),
            'latent_by_action': wandb.Image(str(output_dir / 'latent_by_action.png')),
            'latent_by_perturbation': wandb.Image(str(output_dir / 'latent_by_perturbation.png')),
            'perturbation_drift': wandb.Image(str(output_dir / 'perturbation_drift.png')),
        })
        wandb.finish()
    
    print('\nVisualization complete!')


if __name__ == '__main__':
    main()
