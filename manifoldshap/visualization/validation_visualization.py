"""Validation visualization utilities: one sequence per action and multi-action plots."""

from pathlib import Path
from typing import Literal, List, Optional, Tuple
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from manifoldshap.visualization.perturbation_viz import (
    visualize_perturbations,
    visualize_perturbations_multi_action,
    generate_manifold_perturbation,
    generate_manifold_perturbation_batched,
    generate_reconstruction,
    create_perturbation_mask,
)
from manifoldshap.visualization.skeleton_viz import (
    plot_skeleton_frame,
    H36M_BONE_CONNECTIONS,
    CMU_BONE_CONNECTIONS,
    NTU_BONE_CONNECTIONS,
    TDPW_BONE_CONNECTIONS,
    get_action_name,
)


def generate_validation_visualizations(
    model: torch.nn.Module,
    val_loader: DataLoader,
    config: dict,
    device: torch.device,
    epoch: int,
    dataset_type: str,
    *,
    actions_per_plot: int = 1,
    sample_mode: Literal['sequence', 'single_frame'] = 'sequence',
    max_actions: Optional[int] = None,
) -> None:
    """Generate and save validation perturbation visualizations.

    Samples one sequence per action from validation (up to max_actions if set),
    then either one figure per action (actions_per_plot=1) or multiple actions
    combined per figure (actions_per_plot>1). Supports future single-frame-per-action
    via sample_mode.

    Args:
        model: The Lie VAE model.
        val_loader: Validation data loader.
        config: Configuration dictionary.
        device: Torch device.
        epoch: Current epoch number (for paths and WandB step).
        dataset_type: Dataset type ('h36m', '3dpw', 'cmu', 'ntu25', 'ntu120').
        actions_per_plot: 1 = one PNG per action; N > 1 = N actions per figure.
        sample_mode: 'sequence' = use full sequence; 'single_frame' = TODO one frame per action.
        max_actions: If set, only visualize this many actions (e.g. 2 for training).
    """
    import matplotlib
    matplotlib.use('Agg')
    import random

    try:
        import wandb
    except ImportError:
        wandb = None

    output_config = config.get('output', {})
    if not output_config.get('save_visualizations', True):
        return

    num_frames = output_config.get('viz_frames', 10)
    show_masked_input = output_config.get('show_masked_input', False)
    work_dir = Path(output_config.get('work_dir', './work_dir'))
    viz_dir = work_dir / 'visualizations' / f'epoch_{epoch:03d}'
    viz_dir.mkdir(parents=True, exist_ok=True)

    if sample_mode == 'single_frame':
        # TODO: pick one frame per action and pass to plotter (one column per action).
        raise NotImplementedError('sample_mode="single_frame" not implemented yet')

    model.eval()
    val_batches = list(val_loader)
    if len(val_batches) == 0:
        print("Warning: No validation batches available")
        return

    # Group batches by most common action; sample one batch per action
    action_to_batch_indices: dict = {}
    for batch_idx, batch in enumerate(val_batches):
        actions = batch['y'].cpu().numpy()
        most_common_action = int(np.bincount(actions).argmax())
        if most_common_action not in action_to_batch_indices:
            action_to_batch_indices[most_common_action] = []
        action_to_batch_indices[most_common_action].append(batch_idx)

    # One sequence per action (optionally capped by max_actions)
    sampled: List[Tuple[int, int]] = []  # (action_id, batch_idx)
    for action_id in sorted(action_to_batch_indices.keys()):
        if max_actions is not None and len(sampled) >= max_actions:
            break
        batch_idx = random.choice(action_to_batch_indices[action_id])
        sampled.append((action_id, batch_idx))

    print(f"Generating validation visualizations: {len(sampled)} actions, actions_per_plot={actions_per_plot}")

    perturbation_types = ['right_arm', 'upper_body', 'lower_body']
    wandb_images = []

    def get_action_label(y: int) -> str:
        if dataset_type in ['h36m', 'cmu', '3dpw']:
            return f"Action {y}"
        if dataset_type in ['ntu25', 'ntu120']:
            try:
                from manifoldshap.visualization import get_action_name
                return get_action_name(y)
            except Exception:
                pass
        return f"Action {y}"

    if actions_per_plot <= 1:
        # One figure per action
        for i, (action_id, batch_idx) in enumerate(sampled):
            batch = val_batches[batch_idx]
            x = batch['x'][0]
            y = batch['y'][0].item()
            action_label = get_action_label(y)
            save_path = viz_dir / f'sample_{i:02d}_action_{y}_perturbations.png'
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
                if wandb is not None and wandb.run is not None:
                    wandb_images.append(wandb.Image(str(save_path), caption=f"Action {y} - {action_label}"))
            except Exception as e:
                print(f"Warning: Failed to generate visualization for action {y}: {e}")
                import traceback
                traceback.print_exc()
    else:
        # Group actions into chunks of actions_per_plot; one figure per chunk
        for chunk_start in range(0, len(sampled), actions_per_plot):
            chunk = sampled[chunk_start:chunk_start + actions_per_plot]
            sequences: List[Tuple[torch.Tensor, int]] = []
            labels: List[str] = []
            for action_id, batch_idx in chunk:
                batch = val_batches[batch_idx]
                x = batch['x'][0]
                y = batch['y'][0].item()
                sequences.append((x, y))
                labels.append(get_action_label(y))
            save_path = viz_dir / f'multi_action_{chunk_start:02d}_to_{chunk_start + len(chunk):02d}_perturbations.png'
            try:
                visualize_perturbations_multi_action(
                    model=model,
                    sequences=sequences,
                    perturbations=perturbation_types,
                    output_path=save_path,
                    dataset_type=dataset_type,
                    device=device,
                    show_masked_input=show_masked_input,
                    num_frames=num_frames,
                    action_labels=labels,
                )
                if wandb is not None and wandb.run is not None:
                    wandb_images.append(wandb.Image(str(save_path), caption=f"Actions {chunk_start}-{chunk_start + len(chunk)}"))
            except Exception as e:
                print(f"Warning: Failed to generate multi-action visualization for chunk {chunk_start}: {e}")
                import traceback
                traceback.print_exc()

    if wandb is not None and wandb.run is not None and wandb_images:
        wandb.log({"val/perturbations": wandb_images}, step=epoch)
    print(f"Saved validation visualizations to {viz_dir}")
    model.train()


def compute_drift_stats_and_frames(
    model: torch.nn.Module,
    loader: DataLoader,
    config: dict,
    device: torch.device,
    dataset_type: str,
    perturbation_types: List[str],
    split_name: str,
    output_dir: Path,
    frame_index: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], np.ndarray]:
    """Compute mean per-joint MPJPE (mm) per (action, perturbation) and one representative frame per cell.

    Iterates over the full loader; for each batch and each perturbation type, runs
    generate_manifold_perturbation_batched once (batched over samples), then accumulates
    per-joint per-frame errors in mm and averages. Stores the first-seen frame (at
    frame_index) per (action, pert_type) as representative. Also computes full (unperturbed)
    reconstruction for the first-seen sample per action for the left column.

    Returns:
        mean_mpjpe_grid: (n_actions, n_pert_types, num_joints), can contain NaN for missing cells.
        repr_orig_grid: (n_actions, n_pert_types, num_joints, 3).
        repr_pert_grid: (n_actions, n_pert_types, num_joints, 3).
        repr_full_recon_grid: (n_actions, num_joints, 3) full reconstruction per action.
        action_ids: (n_actions,) sorted action IDs that appear in the data.
        perturbation_types: same list as input.
        valid_mask: (n_actions, n_pert_types) bool, True where we have at least one sample.
    """
    import matplotlib
    matplotlib.use('Agg')
    from tqdm import tqdm

    model.eval()
    scale = config['data'].get('ggmotion', {}).get('scale', 100)
    num_actions_config = config['model'].get('num_actions', 15)
    num_joints = config['model']['input_size'] // 3

    # Accumulate per (action_id, pert_type): list of (T, num_joints) error arrays in mm
    accum: dict = defaultdict(lambda: defaultdict(list))
    # First-seen (action_id, pert_type) -> (orig_frame (V,3), pert_frame (V,3))
    repr_orig: dict = defaultdict(dict)
    repr_pert: dict = defaultdict(dict)
    # First-seen action_id -> full (unperturbed) reconstruction frame (V, 3)
    repr_full_recon: dict = {}

    n_pert = len(perturbation_types)
    for batch in tqdm(loader, desc=f'Drift stats ({split_name})'):
        x_batch = batch['x']
        y_batch = batch['y']
        if y_batch.dim() > 1:
            y_batch = y_batch.squeeze(-1)
        B, T, D = x_batch.shape
        if frame_index is None:
            frame_index_use = T // 2
        else:
            frame_index_use = min(frame_index, T - 1)

        # Batched path: one pass per perturbation type over the whole batch
        for pert_name in perturbation_types:
            try:
                mask = create_perturbation_mask(
                    pert_name, T, num_joints, num_persons=1,
                    dataset_type=dataset_type, device=device,
                    batch_size=B,
                )
                x_pert_batch, _ = generate_manifold_perturbation_batched(
                    model, x_batch, y_batch, mask, device
                )
            except Exception:
                continue
            orig_np_batch = x_batch.cpu().numpy().reshape(B, T, num_joints, 3)
            pert_np_batch = x_pert_batch.numpy().reshape(B, T, num_joints, 3)
            for b in range(B):
                y = int(y_batch[b].item())
                err = np.linalg.norm(orig_np_batch[b] - pert_np_batch[b], axis=-1) * scale  # (T, num_joints) mm
                accum[y][pert_name].append(err)
                if pert_name not in repr_orig[y]:
                    repr_orig[y][pert_name] = orig_np_batch[b, frame_index_use].copy()
                    repr_pert[y][pert_name] = pert_np_batch[b, frame_index_use].copy()
                    # Full (unperturbed) reconstruction for first-seen sample per action (for left column)
                    if y not in repr_full_recon:
                        try:
                            x_sample = x_batch[b:b + 1].squeeze(0)
                            y_sample = y_batch[b].item()
                            full_recon = generate_reconstruction(
                                model, x_sample, torch.tensor(y_sample, device=device), device
                            )
                            full_recon_np = full_recon.numpy().reshape(T, num_joints, 3)
                            repr_full_recon[y] = full_recon_np[frame_index_use].copy()
                        except Exception:
                            pass

    # Build sorted action list and grids
    action_ids_sorted = sorted(accum.keys())
    n_actions = len(action_ids_sorted)
    if n_actions == 0:
        print("Warning: No (action, perturbation) data collected; skipping drift stats save.")
        return (
            np.zeros((0, n_pert, num_joints)),
            np.zeros((0, n_pert, num_joints, 3)),
            np.zeros((0, n_pert, num_joints, 3)),
            np.zeros((0, num_joints, 3)),
            np.array([], dtype=int),
            perturbation_types,
            np.zeros((0, n_pert), dtype=bool),
        )
    action_to_row = {aid: i for i, aid in enumerate(action_ids_sorted)}
    pert_to_col = {p: j for j, p in enumerate(perturbation_types)}

    mean_mpjpe_grid = np.full((n_actions, n_pert, num_joints), np.nan)
    repr_orig_grid = np.full((n_actions, n_pert, num_joints, 3), np.nan)
    repr_pert_grid = np.full((n_actions, n_pert, num_joints, 3), np.nan)
    repr_full_recon_grid = np.full((n_actions, num_joints, 3), np.nan)
    valid_mask = np.zeros((n_actions, n_pert), dtype=bool)

    for action_id in action_ids_sorted:
        i = action_to_row[action_id]
        for pert_name in perturbation_types:
            j = pert_to_col[pert_name]
            lst = accum[action_id].get(pert_name, [])
            if not lst:
                continue
            stacked = np.concatenate(lst, axis=0)  # (total_frames, num_joints)
            mean_mpjpe_grid[i, j, :] = np.nanmean(stacked, axis=0)
            valid_mask[i, j] = True
            if pert_name in repr_orig[action_id]:
                repr_orig_grid[i, j] = repr_orig[action_id][pert_name]
                repr_pert_grid[i, j] = repr_pert[action_id][pert_name]
        if action_id in repr_full_recon:
            repr_full_recon_grid[i] = repr_full_recon[action_id]

    n_full_recon = np.sum(~np.any(np.isnan(repr_full_recon_grid), axis=(1, 2)))
    print(f"Full recon column: {int(n_full_recon)}/{n_actions} actions (rerun with --no-load-drift-stats if you loaded an old NPZ and need this column).")

    # Save NPZ
    viz_dir = Path(output_dir) / 'visualizations'
    viz_dir.mkdir(parents=True, exist_ok=True)
    npz_path = viz_dir / f'drift_stats_{split_name}.npz'
    np.savez(
        npz_path,
        mean_mpjpe_per_joint=mean_mpjpe_grid,
        repr_orig=repr_orig_grid,
        repr_pert=repr_pert_grid,
        repr_full_recon=repr_full_recon_grid,
        action_ids=np.array(action_ids_sorted),
        perturbation_types=np.array(perturbation_types, dtype=object),
        valid_mask=valid_mask,
    )
    print(f"Saved drift stats to {npz_path}")

    return mean_mpjpe_grid, repr_orig_grid, repr_pert_grid, repr_full_recon_grid, np.array(action_ids_sorted), perturbation_types, valid_mask


def plot_drift_grid(
    mean_mpjpe_grid: np.ndarray,
    repr_orig_grid: np.ndarray,
    repr_pert_grid: np.ndarray,
    action_ids: np.ndarray,
    perturbation_types: List[str],
    dataset_type: str,
    output_path: Path,
    split_name: str,
    valid_mask: np.ndarray,
    repr_full_recon_grid: Optional[np.ndarray] = None,
) -> None:
    """Plot grid of 3D skeletons: optional left column = full recon on orig; then cols=perturbations with joints colored by mean MPJPE (jet)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import colors
    from matplotlib.gridspec import GridSpec
    from mpl_toolkits.mplot3d import Axes3D

    try:
        from manifoldshap.perturbations.drift_utils import get_h36m_action_name as _get_h36m
    except ImportError:
        _get_h36m = None

    n_actions, n_pert, num_joints, _ = repr_orig_grid.shape
    has_full_recon = (
        repr_full_recon_grid is not None
        and getattr(repr_full_recon_grid, 'ndim', 0) == 3
        and repr_full_recon_grid.shape[0] == n_actions
        and repr_full_recon_grid.shape[1] == num_joints
    )
    n_cols = (1 if has_full_recon else 0) + n_pert
    vmax = np.nanmax(mean_mpjpe_grid) if np.any(np.isfinite(mean_mpjpe_grid)) else 1.0
    norm = colors.Normalize(vmin=0.0, vmax=vmax)

    if dataset_type == 'h36m' and _get_h36m is not None:
        def action_label(aid):
            return _get_h36m(int(aid))
    else:
        def action_label(aid):
            return get_action_name(int(aid))

    if dataset_type == 'h36m':
        bone_connections = H36M_BONE_CONNECTIONS
    elif dataset_type == 'cmu':
        bone_connections = CMU_BONE_CONNECTIONS
    elif dataset_type in ['3dpw', 'tdpw']:
        bone_connections = TDPW_BONE_CONNECTIONS
    else:
        bone_connections = NTU_BONE_CONNECTIONS

    # Grid: optional 1 col full recon + n_pert perturbation cols + colorbar
    fig = plt.figure(figsize=(n_cols * 3 + 1.2, n_actions * 3.75))
    width_ratios = ([1.0] * n_cols) + [0.02]
    gs = GridSpec(n_actions, n_cols + 1, figure=fig, width_ratios=width_ratios, hspace=0.005, wspace=0.0005)

    axes = np.empty((n_actions, n_cols), dtype=object)
    for i in range(n_actions):
        for j in range(n_cols):
            axes[i, j] = fig.add_subplot(gs[i, j], projection='3d')
    cax = fig.add_subplot(gs[:, -1])

    for i in range(n_actions):
        for j in range(n_cols):
            ax = axes[i, j]
            col_0_is_full_recon = has_full_recon and j == 0
            pert_j = (j - 1) if has_full_recon else j  # index into perturbation_types
            if col_0_is_full_recon:
                # Left column: full (unperturbed) reconstruction on top of light gray original
                orig = repr_orig_grid[i, 0].copy()  # same orig for any pert
                recon = repr_full_recon_grid[i]
                if np.any(np.isnan(recon)):
                    ax.text(0.5, 0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                    ax.set_axis_off()
                    if j == 0:
                        ax.text2D(-0.12, 0.5, action_label(action_ids[i]), transform=ax.transAxes, fontsize=14, va='center')
                    if i == 0:
                        ax.set_title('Full recon', fontsize=18)
                    continue
                plot_skeleton_frame(
                    orig, ax, dataset_type=dataset_type,
                    color_joints='lightgray', color_bones='lightgray',
                )
                # Overlay full recon in black
                rx, ry, rz = recon[:, 0], recon[:, 2], recon[:, 1]
                for (ii, jj) in bone_connections:
                    ax.plot(
                        [rx[ii], rx[jj]], [ry[ii], ry[jj]], [rz[ii], rz[jj]],
                        color='black', linewidth=1.5, alpha=0.8,
                    )
                ax.scatter(rx, ry, rz, color='black', s=37, alpha=0.9, edgecolors='black', linewidths=0.3)
                cell_coords = np.vstack([orig, recon])
            else:
                # Perturbation column
                if not valid_mask[i, pert_j]:
                    ax.text(0.5, 0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                    ax.set_axis_off()
                    if j == 0:
                        ax.text2D(-0.12, 0.5, action_label(action_ids[i]), transform=ax.transAxes, fontsize=14, va='center')
                    if i == 0:
                        ax.set_title(perturbation_types[pert_j].replace('_', ' '), fontsize=18)
                    continue
                orig = repr_orig_grid[i, pert_j]
                pert = repr_pert_grid[i, pert_j]
                mpjpe = mean_mpjpe_grid[i, pert_j]
                plot_skeleton_frame(
                    orig, ax, dataset_type=dataset_type,
                    color_joints='lightgray', color_bones='lightgray',
                )
                plot_x = pert[:, 0]
                plot_y = pert[:, 2]
                plot_z = pert[:, 1]
                for (ii, jj) in bone_connections:
                    ax.plot(
                        [plot_x[ii], plot_x[jj]], [plot_y[ii], plot_y[jj]], [plot_z[ii], plot_z[jj]],
                        color='black', linewidth=1.5, alpha=0.8,
                    )
                ax.scatter(
                    plot_x, plot_y, plot_z,
                    c=mpjpe, cmap='jet', norm=norm, s=37, alpha=0.9,
                    edgecolors='black', linewidths=0.3,
                )
                cell_coords = np.vstack([orig, pert])

            # Per-frame limits and aspect
            cell_valid = cell_coords[~np.any(np.isnan(cell_coords), axis=1)]
            if cell_valid.size > 0:
                c_lo, c_hi = float(np.min(cell_valid)), float(np.max(cell_valid))
                pad = (c_hi - c_lo) * 0.005 if c_hi > c_lo else 0.02
                lim_lo, lim_hi = c_lo - pad, c_hi + pad
            else:
                lim_lo, lim_hi = -0.5, 0.5
            ax.set_box_aspect([1, 1, 1])
            ax.use_sticky_edges = False
            ax.set_xlim(lim_lo, lim_hi)
            ax.set_ylim(lim_lo, lim_hi)
            ax.set_zlim(lim_lo, lim_hi)
            ax.margins(0)
            ax.set_axis_off()
            if j == 0:
                ax.text2D(-0.12, 0.5, action_label(action_ids[i]), transform=ax.transAxes, fontsize=14, va='center')
            if i == 0:
                ax.set_title(
                    'Full recon' if col_0_is_full_recon else perturbation_types[pert_j].replace('_', ' '),
                    fontsize=18,
                )

    sm = plt.cm.ScalarMappable(cmap='jet', norm=norm)
    sm.set_array([])
    fig.colorbar(sm, cax=cax, label='Mean MPJPE (mm)')
    fig.suptitle(f'Per-joint mean drift (mm) by action and perturbation — {split_name}', fontsize=12, y=1.0)
    plt.tight_layout(pad=0.01)

    # Hard crop: expand each 3D axes and clip to grid cell so we only see the center (skeleton)
    from matplotlib.patches import Rectangle
    expand_x = 0.75
    expand_y = 0.35
    for i in range(n_actions):
        for j in range(n_cols):
            ax = axes[i, j]
            pos = ax.get_position()
            new_w = pos.width * (1 + expand_x)
            new_h = pos.height * (1 + expand_y)
            new_x0 = pos.x0 - (new_w - pos.width) / 2
            new_y0 = pos.y0 - (new_h - pos.height) / 2
            ax.set_position([new_x0, new_y0, new_w, new_h])
            clip_rect = Rectangle(
                (pos.x0, pos.y0), pos.width, pos.height,
                transform=fig.transFigure,
            )
            ax.set_clip_path(clip_rect)

    plt.savefig(output_path, dpi=150, bbox_inches='tight', pad_inches=0.01)
    plt.close()
    print(f"Saved drift grid to {output_path}")
