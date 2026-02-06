# ManifoldSHAP: SHAP Analysis on Lie Manifolds for Motion Prediction

A framework for explainable AI in human motion prediction using SHAP analysis on Lie group manifolds. Train variational autoencoders (VAEs) on exact motion sequences from prediction models like GGMotion, then use learned manifold representations to generate perturbations that reveal which body parts matter most for accurate predictions.

## Overview

ManifoldSHAP enables interpretability of motion prediction models by:
1. Training a Lie VAE on **exact** input sequences that match the target model's preprocessing
2. Learning a smooth manifold representation of realistic human motion
3. Perturbing inputs by masking body part coalitions in latent space
4. Computing SHAP values by comparing predictions on original vs perturbed inputs

**Key Innovation**: The GGMotion wrapper ensures `wrapper[i]['x'] == ggmotion[i].input_seq` with zero numerical difference (verified), making SHAP analysis mathematically valid.

## Key Features

- **GGMotion Wrapper**: Exact sequence correspondence for valid SHAP analysis (H36M, 3DPW, CMU)
- **Lie VAE**: Recurrent VAE with Lie algebra parameterization for rotation-aware motion modeling
- **Body Part Coalitions**: Mask specific body regions (left arm, right leg, etc.) in latent space
- **Multi-Dataset Support**: H36M (22 joints), 3DPW (23 joints), CMU (25 joints), NTU RGB+D (25 joints)
- **Distributed Training**: PyTorch Lightning with DDP for multi-GPU training
- **Hyperparameter Sweeps**: WandB integration for systematic parameter tuning

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.13+
- CUDA 11.7+ (for GPU acceleration)
- Access to GGMotion repository (for SHAP analysis)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/manifoldshap.git
cd manifoldshap

# Install with Poetry (recommended)
poetry install

# Or with pip
pip install -e .

# Verify installation
python -c "from manifoldshap.data import GGMotionInputWrapper; print('OK')"
python -c "from manifoldshap.models import LieVAE; print('OK')"
```

### GGMotion Setup (Required for SHAP)

The GGMotion wrapper requires access to the GGMotion repository:

```bash
# Clone GGMotion to parent directory
cd ..
git clone https://github.com/wei-mao-2019/GGMotion.git
cd manifoldshap

# Verify GGMotion is accessible
python scripts/verify_ggmotion_exact_match.py --dataset h36m --h36m-path data/h36m/h36m
```

## Quick Start

### SHAP Analysis (H36M, 3DPW, CMU)

**Step 1: Verify exact sequence matching**

This is **critical** - ensures wrapper produces identical sequences to GGMotion:

```bash
# Test H36M
python scripts/verify_ggmotion_exact_match.py \
  --dataset h36m \
  --h36m-path data/h36m/h36m \
  --test-shapes

# Test 3DPW
python scripts/verify_ggmotion_exact_match.py \
  --dataset 3dpw \
  --tdpw-path data/3DPW \
  --test-shapes

# Expected output: "✓ MATCH (max_diff=0.00e+00)" for all samples
```

**Step 2: Train Lie VAE on exact GGMotion inputs**

> **Note**: Models are now trained with KL regularization (`lambda_kl_qr: 0.01`) to ensure perturbations stay on the manifold of plausible human poses. This regularizes the masked encoder to match the encoder distribution during training.

```bash
# H36M (182,327 samples, ~1,424 batches/epoch)
python3 train/train_lie_vae.py \
  --config train_configs/lie_vae_h36m_shap.yaml \

# 3DPW (22,829 samples, ~1,426 batches/epoch)
python3 train/train_lie_vae.py \
  --config train_configs/lie_vae_3dpw_shap.yaml \

# CMU (when data available)
python3 train/train_lie_vae.py \
  --config train_configs/lie_vae_cmu_shap.yaml \
```

**Monitor training metrics**:
- `train/loss`, `val/loss` - Overall reconstruction quality
- `train/kl_qr`, `val/kl_qr` - Masked encoder regularization (target: 5-10)
- Lower `kl_qr` → Better on-manifold perturbations

**Step 3: Perform SHAP analysis**

```bash
# Compute SHAP values for body part coalitions
python scripts/compute_shap.py \
  --checkpoint work_dir/lie_vae_h36m_shap/best.ckpt \
  --ggmotion-checkpoint path/to/ggmotion.pt \
  --dataset-path data/h36m/h36m \
  --coalitions left_arm right_arm left_leg right_leg torso \
  --num-samples 1000
```

### NTU RGB+D Training

For NTU datasets, use the native dataset loaders (not GGMotion wrapper):

```bash
# NTU25 (60 action classes)
python train/train_lie_vae_ntu25.py \
  --config train_configs/lie_vae_ntu25.yaml

# NTU120 (120 action classes)
python train/train_lie_vae_ntu120.py \
  --config train_configs/lie_vae_ntu120.yaml
```

## Architecture

### GGMotion Wrapper (SHAP Mode)

The wrapper ensures **exact correspondence** with GGMotion inputs:

```python
# GGMotion's preprocessing (in their codebase)
ggmotion_dataset = H36motion3D(path, input_n=10, output_n=10, ...)
input_seq, output_seq, all_seqs = ggmotion_dataset[i]  # (22, 3, 10)

# Our wrapper extracts the same data
wrapper = GGMotionInputWrapper(ggmotion_dataset, 'h36m')
sample = wrapper[i]
sample['x']  # (10, 66) - EXACT same values, just reshaped

# Verified: np.allclose(input_seq.reshaped, sample['x']) == True
#           with max_diff = 0.00e+00
```

**Why this matters for SHAP**:
- SHAP compares predictions on original vs perturbed inputs
- If `wrapper[i] != ggmotion[i]`, we'd be comparing predictions on **different sequences**
- Results would be meaningless

**How we guarantee exactness**:
- Use GGMotion's code directly (no replication)
- Wrapper simply extracts `input_seq` and reshapes
- Automatic verification via `verify_ggmotion_exact_match.py`

### Lie VAE Model

Self-contained recurrent VAE with Lie algebra parameterization:

```
Input (10, D) → GRU Encoder → Latent (z) → GRU Decoder → Output (10, D)
                    ↓
                 μ, log(σ²)
                    ↓
            Reparameterization
                    ↓
                  z ~ N(μ, σ²)
```

**Components**:
- **GaussianGRU**: Recurrent encoder outputting Gaussian distribution parameters
- **DecoderGRULie**: Decoder with Lie algebra for rotation-aware outputs
- **MaskedGaussianGRU**: Masked encoder for coalition-based perturbations
- **ELBO Loss**: Reconstruction loss + KL divergence + **KL regularization**

**Training Loss**:
```
L = MSE(x, x_recon) + λ_kld * KL(q(z|x) || p(z)) + λ_qr * KL(q(z|x) || r(z|x_S))
    ^^^^^^^^^^^^^^    ^^^^^^^^^^^^^^^^^^^^^^^^^    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    Reconstruction    VAE regularization           Masked encoder regularization
                      (smooth latent space)        (on-manifold perturbations)
```

Where:
- `q(z|x)` = Encoder distribution (from full input)
- `p(z)` = Prior distribution (from previous timesteps)
- `r(z|x_S)` = Masked encoder distribution (from partially observed input)
- `x_S` = Masked input (e.g., right arm hidden)

**Why KL regularization matters**:
- Without `λ_qr`: Masked encoder never receives gradients → produces off-manifold samples
- With `λ_qr`: Masked encoder learns to match encoder → produces realistic perturbations
- Result: SHAP perturbations stay on the manifold of plausible human poses

**Key Properties**:
- Processes sequences timestep-by-timestep
- Learns smooth manifold of realistic human motion
- Supports masking of body part coalitions in latent space
- Preserves rotation structure via Lie algebra
- **Guarantees on-manifold perturbations via KL regularization**

## Project Structure

```
manifoldshap/
├── data/
│   ├── ggmotion_input_wrapper.py    # SHAP wrapper (CRITICAL)
│   ├── ntu25_lie_dataset.py         # NTU RGB+D 60 classes
│   ├── ntu120_lie_dataset.py        # NTU RGB+D 120 classes
│   ├── feeder_ntu.py                # NTU data feeder
│   ├── preprocessing/               # NTU preprocessing utilities
│   ├── bone_pairs.py                # Skeleton structure definitions
│   └── tools.py                     # Data utilities
├── models/
│   ├── lie_vae.py                   # Core Lie VAE implementation
│   └── lie_vae_lightning.py         # PyTorch Lightning wrapper
├── losses/
│   └── elbo.py                      # ELBO loss function
├── graph/
│   ├── ntu_rgb_d.py                 # NTU skeleton graph
│   └── tools.py                     # Graph utilities
├── perturbations/
│   ├── body_parts.py                # Body part definitions
│   └── coalition.py                 # Coalition-based masking
├── shap/
│   └── manifold_shap.py             # SHAP analysis implementation
└── visualization/
    └── skeleton_viz.py              # Skeleton visualization

scripts/
├── train_lie_vae.py                 # Universal training script
├── train_lie_vae_ddp.py             # Distributed training
├── train_lie_vae_ntu25.py           # NTU25 specific
├── train_lie_vae_ntu120.py          # NTU120 specific
├── verify_ggmotion_exact_match.py   # Wrapper verification (CRITICAL)
├── compute_shap.py                  # SHAP analysis
├── visualize_sequences.py           # Sequence visualization
├── visualize_manifold_perturbations.py  # Manifold perturbation visualization
├── analyze_kl_divergence.py         # KL divergence analysis for debugging
├── visualize_latent.py              # Latent space visualization
├── analyze_sweep.py                 # Sweep analysis
└── sweep_lie_vae.sh                 # Hyperparameter sweep

train_configs/
├── lie_vae_h36m_shap.yaml          # H36M SHAP config
├── lie_vae_3dpw_shap.yaml          # 3DPW SHAP config
├── lie_vae_cmu_shap.yaml           # CMU SHAP config
├── lie_vae_h36m.yaml               # H36M reference config
├── lie_vae_3dpw.yaml               # 3DPW reference config
├── lie_vae_ntu25.yaml              # NTU25 config
├── lie_vae_ntu120.yaml             # NTU120 config
├── sweep_lie_vae_h36m_shap.yaml    # H36M hyperparameter sweep
├── sweep_lie_vae_3dpw_shap.yaml    # 3DPW hyperparameter sweep
├── sweep_lie_vae_cmu_shap.yaml     # CMU hyperparameter sweep
└── sweep_lie_vae.yaml              # NTU hyperparameter sweep

tests/
├── test_vae.py                      # VAE unit tests
├── test_losses.py                   # Loss function tests
├── test_perturbations.py            # Perturbation tests
└── test_shap.py                     # SHAP tests
```

## Configuration

### SHAP Mode (GGMotion Wrapper)

Example: `train_configs/lie_vae_h36m_shap.yaml`

```yaml
model:
  type: lie_vae
  input_size: 66                      # 22 joints × 3 coordinates
  latent_dim: 30
  hidden_size: 128
  num_actions: 15

data:
  path: data/h36m/h36m
  use_ggmotion_wrapper: true          # CRITICAL: Enables SHAP mode
  aug: true
  
  ggmotion:
    input_n: 10                       # Input frames to GGMotion
    output_n: 10                      # Output frames from GGMotion
    scale: 100                        # GGMotion scale factor
    sample_rate: 2                    # Downsample 50Hz → 25Hz

training:
  epochs: 200
  batch_size: 128
  lr: 0.0002
  lambda_kld: 0.01                    # KL divergence weight (posterior || prior)
  lambda_kl_qr: 0.01                  # KL regularization weight (encoder || masked_encoder)
  kl_qr_mask_ratio: 0.3               # Masking ratio for regularization (30% masked)
  use_kl_qr: true                     # Enable masked encoder regularization
  tf_ratio: 0.6                       # Teacher forcing ratio

output:
  work_dir: ./work_dir/lie_vae_h36m_shap
```

**Key parameters**:
- `use_ggmotion_wrapper: true`: Uses GGMotion datasets directly
- `input_n: 10`: Number of input frames (what we perturb for SHAP)
- `output_n: 10/12`: Number of output frames (dataset dependent)
- `scale: 100`: GGMotion's normalization scale
- `lambda_kl_qr: 0.01`: **CRITICAL** - Regularizes masked encoder to produce on-manifold perturbations

### Native Mode (NTU)

Example: `train_configs/lie_vae_ntu25.yaml`

```yaml
model:
  input_size: 75                      # 25 joints × 3 coordinates
  num_actions: 60

data:
  path: data/ntu/nturgbd_skeletons_s001_to_s017
  motion_length: 60                   # Sequence length
  debug: false

training:
  epochs: 200
  batch_size: 32
```

## SHAP Workflow

### Training Phase

```bash
# Train Lie VAE on EXACT GGMotion inputs
python train/train_lie_vae.py --config train_configs/lie_vae_h36m_shap.yaml
```

**What this does**:
1. Loads GGMotion's H36M dataset via wrapper
2. Extracts 182,327 10-frame input sequences
3. Trains Lie VAE to model the manifold of these sequences
4. Learns to encode/decode realistic human motion

### SHAP Analysis Phase

```python
import sys
sys.path.insert(0, '/home/papillon/code/GGMotion')

from utils.data_loader import H36motion3D
from manifoldshap.models import LieVAE
from manifoldshap.perturbations import mask_body_part
import torch

# 1. Load GGMotion dataset (test set)
gg_dataset = H36motion3D(
    path_to_data='data/h36m/h36m',
    actions='all',
    input_n=10,
    output_n=10,
    split=1,  # Test split
    scale=100,
    sample_rate=2,
    aug=False,
)

# 2. Load trained Lie VAE
lie_vae = LieVAE.load_from_checkpoint('work_dir/lie_vae_h36m_shap/best.ckpt')
lie_vae.eval()

# 3. Load GGMotion model
ggmotion_model = torch.load('path/to/ggmotion.pt')
ggmotion_model.eval()

# 4. Select sequence to analyze
idx = 12345
input_seq, output_seq, all_seqs = gg_dataset[idx]  # (22, 3, 10)

# 5. Original prediction
with torch.no_grad():
    pred_original = ggmotion_model(input_seq)  # GGMotion format

# 6. Perturb with SHAP coalition (e.g., mask left arm)
# Reshape for Lie VAE: (22, 3, 10) → (10, 66)
input_flat = torch.from_numpy(
    input_seq.transpose(2, 0, 1).reshape(10, 66)
).float()

# Encode to latent space
with torch.no_grad():
    z = lie_vae.encode(input_flat)

# Mask left arm coalition in latent space
z_perturbed = mask_body_part(z, coalition=['left_arm'])

# Decode perturbed sequence
with torch.no_grad():
    input_perturbed_flat = lie_vae.decode(z_perturbed)  # (10, 66)

# Reshape back to GGMotion format: (10, 66) → (22, 3, 10)
input_perturbed = input_perturbed_flat.reshape(10, 22, 3).permute(1, 2, 0)

# 7. Perturbed prediction
with torch.no_grad():
    pred_perturbed = ggmotion_model(input_perturbed)

# 8. Compute SHAP value
import numpy as np
shap_value = np.linalg.norm(pred_original.cpu().numpy() - pred_perturbed.cpu().numpy())

print(f"SHAP value for left arm: {shap_value:.4f}")
# Interpretation: How much does masking the left arm affect GGMotion's prediction?
```

### Interpreting Results

**High SHAP value** → Body part strongly influences prediction
**Low SHAP value** → Body part weakly influences prediction

Example insights:
- Walking: Legs have high SHAP values, arms have low values
- Reaching: Arms have high SHAP values, legs have low values
- Sitting down: Torso and legs have high values

## Visualization

### Generating Perturbation Visualizations

Visualize manifold perturbations for any trained checkpoint to verify that perturbations stay on the manifold of plausible human poses.

> **⚠️ IMPORTANT**: Only models trained with KL regularization (`lambda_kl_qr > 0`) will produce on-manifold perturbations. Older checkpoints trained without this term will generate unrealistic poses with broken skeletons and extreme deformations.

#### Training Models with KL Regularization

To generate realistic, on-manifold perturbations, train (or retrain) your model with the KL regularization term enabled:

```yaml
# In train_configs/lie_vae_h36m_shap.yaml
training:
  lambda_kl_qr: 0.01       # KL regularization weight (encoder || masked_encoder)
  kl_qr_mask_ratio: 0.3    # Masking ratio (30% of joints masked)
  use_kl_qr: true          # Enable regularization
```

Then train:
```bash
# Train new model with KL regularization
python3 train/train_lie_vae.py \
    --config train_configs/lie_vae_h36m_shap.yaml
```

#### Basic Usage

```bash
# Visualize perturbations from a checkpoint trained WITH KL regularization
python3 scripts/visualize_manifold_perturbations.py \
    --checkpoint work_dir/lie_vae_h36m_shap/checkpoints/best_epochXXX_valX.XXXX.pth \
    --config train_configs/lie_vae_h36m_shap.yaml \
    --num_sequences 5 \
    --perturbations right_arm left_arm upper_body lower_body first_half
```

#### Available Perturbation Types

**Spatial (body part) perturbations:**
- `right_arm` - Right shoulder + elbow + wrist
- `left_arm` - Left shoulder + elbow + wrist
- `right_leg` - Right hip + knee + ankle
- `left_leg` - Left hip + knee + ankle
- `upper_body` - Torso + both arms
- `lower_body` - Pelvis + both legs
- `torso` - Spine + chest + shoulders

**Temporal perturbations:**
- `first_half` - First 50% of sequence

#### Output Format

The script generates multi-row visualizations saved to:
```
work_dir/lie_vae_h36m_shap/perturbations/
├── seq_0000_action_00_perturbations.png
├── seq_0001_action_05_perturbations.png
└── ...
```

Each visualization shows:
- **Row 1**: Original sequence (green skeleton)
- **Row 2+**: Perturbed sequences (colored) overlaid on pale gray original

#### Quality Checks

**Requirements for on-manifold perturbations:**

1. ✅ **Model trained with KL regularization** (`lambda_kl_qr > 0`)
   - Without this, perturbations will be off-manifold regardless of other settings
   - The masked encoder must receive gradients during training

2. ✅ **Anatomical plausibility** - No dislocated joints
3. ✅ **Constant bone lengths** - Skeleton structure preserved
4. ✅ **Smooth motion** - No sudden jumps or artifacts

**Debugging off-manifold perturbations:**

If perturbations show large deformations or broken skeletons:
- ❌ **Model trained without `lambda_kl_qr`**: Retrain with KL regularization enabled
- ❌ **KL divergence too high** (> 20): Increase `lambda_kl_qr` to 0.05 or 0.1
- ❌ **KL divergence too low** (< 1): Decrease `lambda_kl_qr` to 0.001
- ✅ **Target range**: KL divergence ≈ 5-10 with `lambda_kl_qr: 0.01`

#### Advanced Options

```bash
# Generate perturbations for specific dataset
python3 scripts/visualize_manifold_perturbations.py \
    --checkpoint work_dir/lie_vae_3dpw_shap/checkpoints/best.pth \
    --config train_configs/lie_vae_3dpw_shap.yaml \
    --num_sequences 10 \
    --perturbations right_arm left_leg torso \
    --output_dir custom_output/

# Analyze KL divergence metrics (diagnostics)
python3 scripts/analyze_kl_divergence.py \
    --checkpoint work_dir/lie_vae_h36m_shap/checkpoints/best_epoch128_val0.0283.pth \
    --config train_configs/lie_vae_h36m_shap.yaml \
    --num_samples 100
```

The KL divergence analysis helps debug perturbation quality:
- **KL < 10**: Good regularization, perturbations should be realistic
- **KL > 20**: Poor regularization, perturbations may be off-manifold
- **Target**: Train models with `lambda_kl_qr: 0.01` to achieve KL ≈ 5-10

### Training with Visualization

During training, perturbation visualizations are automatically generated when saving the best model:

```yaml
# In config file (e.g., train_configs/lie_vae_h36m_shap.yaml)
output:
  save_visualizations: true    # Enable automatic visualization
  num_viz_sequences: 5         # Number of validation samples to visualize
  viz_frames: 10               # Number of frames to display
```

Visualizations are saved to:
```
work_dir/lie_vae_h36m_shap/visualizations/epoch_XXX/
├── reconstructions/
│   ├── sample_00_reconstruction.png
│   └── ...
└── perturbations/
    ├── sample_00_perturbations.png
    └── ...
```

And logged to WandB:
- `val/reconstructions` - Input (green) vs Reconstruction (red)
- `val/perturbations` - Original (gray) vs Perturbed (colored) by body part

## Distributed Training

### Multi-GPU with DDP

```bash
# 4 GPUs
python train/train_lie_vae_ddp.py \
  --config train_configs/lie_vae_h36m_shap.yaml \
  --gpus 4

# Specific GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 python train/train_lie_vae_ddp.py \
  --config train_configs/lie_vae_h36m_shap.yaml \
  --gpus 4
```

### Multi-Node Training

```bash
# Node 0 (master)
python train/train_lie_vae_ddp.py \
  --config train_configs/lie_vae_h36m_shap.yaml \
  --gpus 8 \
  --num-nodes 2 \
  --node-rank 0 \
  --master-addr 192.168.1.1 \
  --master-port 12345

# Node 1 (worker)
python train/train_lie_vae_ddp.py \
  --config train_configs/lie_vae_h36m_shap.yaml \
  --gpus 8 \
  --num-nodes 2 \
  --node-rank 1 \
  --master-addr 192.168.1.1 \
  --master-port 12345
```

## Hyperparameter Tuning

### WandB Sweeps

**H36M SHAP sweep:**
```bash
# Initialize sweep
wandb sweep train_configs/sweep_lie_vae_h36m_shap.yaml

# Run sweep agent
wandb agent your-entity/manifoldshap-lie-h36m-shap/sweep-id

# Run multiple agents in parallel (different GPUs)
CUDA_VISIBLE_DEVICES=0 wandb agent <sweep-id> &
CUDA_VISIBLE_DEVICES=1 wandb agent <sweep-id> &
CUDA_VISIBLE_DEVICES=2 wandb agent <sweep-id> &
```

**3DPW SHAP sweep:**
```bash
wandb sweep train_configs/sweep_lie_vae_3dpw_shap.yaml
wandb agent your-entity/manifoldshap-lie-3dpw-shap/sweep-id
```

**CMU SHAP sweep:**
```bash
wandb sweep train_configs/sweep_lie_vae_cmu_shap.yaml
wandb agent your-entity/manifoldshap-lie-cmu-shap/sweep-id
```

**NTU sweep:**
```bash
wandb sweep train_configs/sweep_lie_vae.yaml
wandb agent your-entity/manifoldshap-lie-ntu25/sweep-id
```

### Key Hyperparameters for SHAP

The most critical hyperparameter for SHAP analysis is **`lambda_kld`** (KL divergence weight):

- **Too low** (< 0.001): Model overfits, perturbations unrealistic → invalid SHAP
- **Too high** (> 0.1): Poor reconstruction → invalid SHAP analysis  
- **Sweet spot**: 0.01-0.05 for most datasets

**H36M considerations** (large, clean data):
- `latent_dim`: 20-48 (22 joints)
- `batch_size`: 64-256 (large dataset, 182k samples)
- `lr`: 0.00005-0.0005 (can be aggressive)
- `lambda_kld`: 0.001-0.1

**3DPW considerations** (small, noisy data):
- `latent_dim`: 16-40 (23 joints)
- `batch_size`: 16-64 (small dataset, 22k samples)
- `lr`: 0.0001-0.001 (need higher for small data)
- `lambda_kld`: 0.005-0.2 (HIGHER for regularization)
- Risk: Overfitting - watch val/mse vs train/mse gap

**CMU considerations** (clean mocap):
- `latent_dim`: 24-48 (25 joints, largest skeleton)
- `batch_size`: 32-128
- `lambda_kld`: 0.001-0.1 (similar to H36M)

## Dataset Information

### H36M (Human3.6M)

- **Joints**: 22 (filtered from 32)
- **Actions**: 15 classes (walking, eating, sitting, etc.)
- **FPS**: 50Hz → 25Hz (downsampled)
- **Train samples**: 182,327 (with sliding windows)
- **Test samples**: 36,465
- **Input format**: (10, 66) - 10 frames, 22 joints × 3
- **Data format**: 3D XYZ positions (converted from exponential map)

### 3DPW (3D People in the Wild)

- **Joints**: 23 (filtered from 24 SMPL joints)
- **Actions**: In-the-wild motion (no action labels)
- **FPS**: 30Hz
- **Train samples**: 22,829 (with sliding windows)
- **Validation samples**: ~12,000
- **Input format**: (10, 69) - 10 frames, 23 joints × 3
- **Data format**: 3D XYZ positions

### CMU Mocap

- **Joints**: 25 (filtered from 38)
- **Actions**: 8 classes
- **FPS**: 60Hz → 30Hz (downsampled)
- **Input format**: (10, 75) - 10 frames, 25 joints × 3
- **Data format**: 3D XYZ positions (converted from exponential map)

### NTU RGB+D

**NTU25** (60 classes):
- **Joints**: 25
- **Actions**: 60 classes
- **Samples**: ~40,000 sequences
- **Input format**: (T, 75) - variable length, 25 joints × 3

**NTU120** (120 classes):
- **Joints**: 25
- **Actions**: 120 classes
- **Samples**: ~114,000 sequences
- **Input format**: (T, 75) - variable length, 25 joints × 3

## Verification and Testing

### Verify GGMotion Wrapper

```bash
# Test exact matching for all datasets
python scripts/verify_ggmotion_exact_match.py \
  --dataset all \
  --h36m-path data/h36m/h36m \
  --tdpw-path data/3DPW

# Expected output:
# H36M: ✓ PASSED (max_diff=0.00e+00)
# 3DPW: ✓ PASSED (max_diff=0.00e+00)
# ✓ Wrappers produce EXACT GGMotion sequences
```

### Run Unit Tests

```bash
# All tests
pytest tests/

# Specific test
pytest tests/test_vae.py -v

# With coverage
pytest tests/ --cov=manifoldshap --cov-report=html
```

## Troubleshooting

### ImportError: No module named 'utils.data_loader'

**Problem**: GGMotion not found or not in Python path.

**Solution**:
```bash
# Ensure GGMotion is at /home/papillon/code/GGMotion
ls /home/papillon/code/GGMotion/utils/data_loader.py

# Or set PYTHONPATH
export PYTHONPATH=/path/to/GGMotion:$PYTHONPATH
```

### FileNotFoundError: data/h36m/S1/walking_1.txt

**Problem**: Incorrect data path in config.

**Solution**: H36M data should be at `data/h36m/h36m/` (note the nested `h36m` directory):
```yaml
data:
  path: data/h36m/h36m  # Correct (note: h36m/h36m)
  # path: data/h36m     # Incorrect
```

### ValueError: Dataset type 'h36m' must use GGMotion wrapper

**Problem**: Trying to use native dataset for H36M/3DPW/CMU.

**Solution**: Use SHAP config with `use_ggmotion_wrapper: true`:
```bash
# Correct
python train/train_lie_vae.py --config train_configs/lie_vae_h36m_shap.yaml

# Incorrect (will raise error)
# python train/train_lie_vae.py --config train_configs/lie_vae_h36m.yaml
```

### CUDA out of memory

**Solutions**:
1. Reduce batch size in config
2. Use gradient accumulation
3. Use smaller model (reduce `hidden_size` or `latent_dim`)
4. Use distributed training across multiple GPUs

## Citation

If you use this code in your research, please cite:

```bibtex
@article{yourpaper2024,
  title={ManifoldSHAP: Explainable Motion Prediction via Lie Group Manifolds},
  author={Your Name},
  journal={Conference/Journal},
  year={2024}
}
```

## License

[Specify your license here, e.g., MIT, Apache 2.0, etc.]

## Acknowledgments

- GGMotion: [wei-mao-2019/GGMotion](https://github.com/wei-mao-2019/GGMotion)
- Human3.6M: [http://vision.imar.ro/human3.6m/](http://vision.imar.ro/human3.6m/)
- 3DPW: [https://virtualhumans.mpi-inf.mpg.de/3DPW/](https://virtualhumans.mpi-inf.mpg.de/3DPW/)
- CMU Mocap: [http://mocap.cs.cmu.edu/](http://mocap.cs.cmu.edu/)
- NTU RGB+D: [https://rose1.ntu.edu.sg/dataset/actionRecognition/](https://rose1.ntu.edu.sg/dataset/actionRecognition/)

## Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com].
