#!/usr/bin/env python3
"""Standalone visualization script: loads a checkpoint and runs perturbation visualizations.

Saves to visualizations/inference/<timestamp>/ and produces one PNG per action per
generation mode:
  - autoregressive  (use_gt_for_unmasked=False) — fully model-generated
  - gt_context      (use_gt_for_unmasked=True)  — unmasked joints come from GT,
                                                   masked joints are autoregressive

By default, automatically finds best_checkpoint_{dataset}.pth in work_dir/checkpoints/,
falling back to any .pth, then any .ckpt in that directory.

Usage:
    # Auto-find best checkpoint:
    python train/run_visualizations.py --config configs/lie_vae_h36m_shap.yaml

    # Explicit checkpoint:
    python train/run_visualizations.py \\
        --config configs/lie_vae_h36m_shap.yaml \\
        --checkpoint work_dir/lie_vae_h36m_shap/checkpoints/best_checkpoint_h36m.pth \\
        [--max-actions 5] [--device 0]
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from manifoldshap.models.lie_vae import LieVAE
from manifoldshap.visualization.perturbation_viz import (
    visualize_perturbations,
    animate_perturbations,
)


# Perturbations to try for each action
PERTURBATION_TYPES = [
    'right_arm',
    'left_arm',
    'upper_body',
    'lower_body',
    'right_side',
    'left_side',
]

# Generation modes: (label, use_gt_for_unmasked)
GENERATION_MODES = [
    ('autoregressive', False),
    ('gt_context',     True),
]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def create_model(config: dict, device: torch.device) -> LieVAE:
    mc = config['model']
    tc = config['training']
    model = LieVAE(
        pose_dim=mc['input_size'],
        latent_dim=mc['latent_dim'],
        hidden_size=mc['hidden_size'],
        num_actions=mc['num_actions'],
        batch_size=tc['batch_size'],
        device=device,
        prior_layers=mc.get('prior_layers', 1),
        posterior_layers=mc.get('posterior_layers', 1),
        decoder_layers=mc.get('decoder_layers', 2),
        num_components=mc.get('num_components', 2),
        use_lie=mc.get('use_lie', True),
        time_counter=mc.get('time_counter', True),
        use_time_mask=mc.get('use_time_mask', False),
    )
    return model.to(device)


def _extract_state_dict(ckpt: dict) -> dict:
    """Extract model state_dict from a checkpoint regardless of format."""
    if 'model_state_dict' in ckpt:
        return ckpt['model_state_dict']
    if 'state_dict' in ckpt:
        # Lightning .ckpt — strip the 'vae.' module prefix
        return {
            k[len('vae.'):]: v
            for k, v in ckpt['state_dict'].items()
            if k.startswith('vae.')
        }
    raise ValueError(f"Unrecognised checkpoint format. Keys: {list(ckpt.keys())}")


def load_checkpoint(model: LieVAE, ckpt_path: str, device: torch.device) -> None:
    """Load a checkpoint into a raw LieVAE model.

    Handles two formats:
    - .pth saved by train_lie_vae.py: keys under 'model_state_dict' (no prefix)
    - .ckpt saved by Lightning: keys under 'state_dict' with 'vae.' prefix
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = _extract_state_dict(ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing:
        print(f"  Missing keys: {missing}")
    if unexpected:
        print(f"  Unexpected keys: {unexpected}")
    epoch = ckpt.get('epoch', '?')
    val_loss = ckpt.get('val_loss', None)
    info = f"epoch {epoch}"
    if val_loss is not None:
        info += f", val_loss {val_loss:.4f}"
    print(f"  Loaded checkpoint ({info}): {ckpt_path}")


def get_device(args_device) -> torch.device:
    if args_device == 'cpu' or not torch.cuda.is_available():
        return torch.device('cpu')
    device_id = int(args_device)
    if device_id >= torch.cuda.device_count():
        print(f"Warning: GPU {device_id} not available, using GPU 0.")
        device_id = 0
    d = torch.device(f'cuda:{device_id}')
    print(f"Using device: {d} ({torch.cuda.get_device_name(device_id)})")
    return d


def create_val_loader(config: dict):
    from manifoldshap.loaders.ggmotion.ggmotion_input_wrapper import (
        create_h36m_lie_dataset,
        ggmotion_input_collate_fn,
    )
    from torch.utils.data import DataLoader

    data_config = config['data']
    ggmotion_config = data_config.get('ggmotion', {})
    train_config = config['training']
    val_config = config.get('validation', {})

    print("Loading train dataset for normalization stats...")
    train_dataset = create_h36m_lie_dataset(
        data_path=data_config['path'],
        split='train',
        **ggmotion_config,
        aug=data_config.get('aug', True),
    )
    train_mean = getattr(train_dataset, 'mean', None)
    train_std = getattr(train_dataset, 'std', None)

    val_split = val_config.get('split', 'test')
    print(f"Loading val dataset (split={val_split})...")
    val_kwargs = {**ggmotion_config, 'aug': False}
    if train_mean is not None:
        val_kwargs['precomputed_mean'] = train_mean
        val_kwargs['precomputed_std'] = train_std
    val_dataset = create_h36m_lie_dataset(
        data_path=data_config['path'],
        split=val_split,
        **val_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config.get('val_batch_size', 64),
        shuffle=False,
        num_workers=4,
        collate_fn=ggmotion_input_collate_fn,
    )
    print(f"  Val batches: {len(val_loader)}")
    return val_loader


def find_best_checkpoint(work_dir: Path, dataset_type: str, model: LieVAE, device: torch.device) -> Path:
    """Locate the best compatible checkpoint under work_dir/checkpoints/.

    Priority:
    1. best_checkpoint_{dataset}.pth (if compatible with model architecture)
    2. Any other .pth in checkpoints/
    3. Any .ckpt (including sub-directories) — Lightning format
    """
    ckpt_dir = work_dir / 'checkpoints'

    def is_compatible(path: Path) -> bool:
        try:
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            sd = _extract_state_dict(ckpt)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            if missing or unexpected:
                print(f"  Skipping {path.name}: {len(missing)} missing, {len(unexpected)} unexpected keys")
                return False
            return True
        except Exception as e:
            print(f"  Skipping {path.name}: {e}")
            return False

    # 1. Named best checkpoint
    named = ckpt_dir / f'best_checkpoint_{dataset_type}.pth'
    if named.exists() and is_compatible(named):
        return named

    # 2. Other .pth files
    for p in sorted(ckpt_dir.glob('*.pth')):
        if p != named and is_compatible(p):
            return p

    # 3. Lightning .ckpt files (may be in sub-directories)
    for p in sorted(ckpt_dir.rglob('*.ckpt')):
        if is_compatible(p):
            return p

    raise FileNotFoundError(
        f"No compatible checkpoint found in {ckpt_dir}. "
        f"Expected best_checkpoint_{dataset_type}.pth or a .ckpt file."
    )


def sample_one_per_action(val_loader, max_actions: int):
    """Return list of (action_id, x, y) — one sequence per action."""
    import random
    import numpy as np

    action_to_samples: dict = {}
    for batch in val_loader:
        xs = batch['x']
        ys = batch['y'].cpu().numpy()
        for i, y in enumerate(ys):
            y = int(y)
            if y not in action_to_samples:
                action_to_samples[y] = []
            action_to_samples[y].append(xs[i])

    sampled = []
    for action_id in sorted(action_to_samples.keys()):
        if len(sampled) >= max_actions:
            break
        x = random.choice(action_to_samples[action_id])
        sampled.append((action_id, x))
    return sampled


def main():
    parser = argparse.ArgumentParser(description="Run perturbation visualizations from checkpoint")
    parser.add_argument('--config', required=True, help='Path to config YAML')
    parser.add_argument('--checkpoint', default=None,
                        help='Path to .ckpt or .pth checkpoint. '
                             'Defaults to best_checkpoint_{dataset}.pth in work_dir/checkpoints/')
    parser.add_argument('--max-actions', type=int, default=5, help='Max actions to visualize')
    parser.add_argument('--device', default='0', help='GPU device ID or "cpu"')
    args = parser.parse_args()

    print("=" * 60)
    print("ManifoldSHAP Perturbation Visualization")
    print("=" * 60)

    config = load_config(args.config)

    # Derive dataset type from config data path
    data_path_lower = config['data']['path'].lower()
    if 'h36m' in data_path_lower or 'human36m' in data_path_lower:
        dataset_type = 'h36m'
    elif '3dpw' in data_path_lower:
        dataset_type = '3dpw'
    elif 'cmu' in data_path_lower:
        dataset_type = 'cmu'
    else:
        dataset_type = 'unknown'

    device = get_device(args.device)

    print("\nCreating model...")
    model = create_model(config, device)

    # Resolve checkpoint path
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        work_dir = Path(config.get('output', {}).get('work_dir', './work_dir'))
        ckpt_path = find_best_checkpoint(work_dir, dataset_type, model, device)
        print(f"Auto-selected checkpoint: {ckpt_path}")

    print("Loading checkpoint...")
    load_checkpoint(model, str(ckpt_path), device)
    model.eval()

    print("\nCreating validation dataloader...")
    val_loader = create_val_loader(config)

    # Output directory: visualizations/inference/<timestamp>/
    work_dir = Path(config.get('output', {}).get('work_dir', './work_dir'))
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = work_dir / 'visualizations' / 'inference' / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {out_dir}")

    output_config = config.get('output', {})
    num_frames = output_config.get('viz_frames', 10)

    print(f"\nSampling {args.max_actions} action(s) from validation set...")
    samples = sample_one_per_action(val_loader, args.max_actions)
    print(f"  Got {len(samples)} action(s): {[a for a, _ in samples]}")

    total = len(samples) * len(GENERATION_MODES)
    done = 0
    for action_id, x in samples:
        for mode_label, use_gt in GENERATION_MODES:
            # ── static PNG ────────────────────────────────────────────────────
            png_path = out_dir / f'action_{action_id:02d}_{mode_label}.png'
            print(f"  [{done+1}/{total}] action={action_id}  mode={mode_label}")
            print(f"    PNG → {png_path.name}")
            try:
                visualize_perturbations(
                    model=model,
                    x=x,
                    y=action_id,
                    perturbations=PERTURBATION_TYPES,
                    output_path=png_path,
                    dataset_type=dataset_type,
                    device=device,
                    num_frames=num_frames,
                    use_gt_for_unmasked=use_gt,
                )
            except Exception as e:
                print(f"    Warning: PNG failed — {e}")
                import traceback; traceback.print_exc()

            # ── animated GIF ──────────────────────────────────────────────────
            gif_path = out_dir / f'action_{action_id:02d}_{mode_label}.gif'
            print(f"    GIF → {gif_path.name}")
            try:
                animate_perturbations(
                    model=model,
                    x=x,
                    y=action_id,
                    perturbations=PERTURBATION_TYPES,
                    output_path=gif_path,
                    dataset_type=dataset_type,
                    device=device,
                    fps=5.0,
                    use_gt_for_unmasked=use_gt,
                )
            except Exception as e:
                print(f"    Warning: GIF failed — {e}")
                import traceback; traceback.print_exc()

            done += 1

    print(f"\nDone! {done} action/mode combos → PNG + GIF each, saved to: {out_dir}")


if __name__ == '__main__':
    main()
