# ManifoldSHAP: SHAP Analysis on Lie Manifolds for Motion Prediction

A framework for explainable AI in human motion prediction using SHAP analysis on Lie group manifolds. We train a recurrent **Lie VAE** on exact motion sequences from prediction models (e.g. GGMotion), learn a smooth manifold of plausible motion, then perturb inputs by masking body-part coalitions in latent space and compute SHAP values to see which body parts matter most for predictions.

**References.** The Lie VAE builds on the recurrent VAE and Lie-algebra decoder from **Action2Motion** (Guo et al., 2020). We add a **masked encoder** for coalition-based SHAP and optional KL regularization so perturbations stay on the manifold.

- **Action2Motion**: Guo, C., Zuo, X., Wang, S., Zou, S., Sun, Q., Deng, A., Gong, M., & Cheng, L. (2020). *Action2motion: Conditioned generation of 3d human motions.* ACM MM. [arXiv:2007.15240](https://arxiv.org/abs/2007.15240)

---

## Model (Lie VAE) — Notation and Math

**Notation**

| Symbol | Meaning |
|--------|--------|
| $x = (x_1,\ldots,x_T)$ | Motion sequence; $x_t \in \mathbb{R}^D$ is the pose at time $t$ (e.g. $D = 66$ for H36M: 22 joints × 3). |
| $a \in \mathbb{R}^A$ | Action conditioning one-hot vector. |
| $\text{cond}_t = [a\,;\,t/(T{-}1)]$ | Condition vector: action concatenated with normalised timestep. |
| $z_t \in \mathbb{R}^L$ | Latent vector at step $t$, sampled via reparameterization. |
| $\text{prior\_vec}_t$ | Autoregressive context: previous reconstruction $\hat{x}_{t-1}$ (or $x_{t-1}$ when teacher-forced); zero-initialised at $t=0$. |
| $h_{\text{prior},t} = [\text{prior\_vec}_t\,;\,\text{cond}_t]$ | Input to the prior network at step $t$. |
| $h_{\text{post},t} = [x_t\,;\,\text{cond}_t]$ | Input to the posterior network at step $t$. |
| $h_{\text{dec},t} = [h_{\text{prior},t}\,;\,z_t]$ | Input to the decoder at step $t$. |
| $S$ | Coalition (subset of joints); $x_{S,t}$ has joints $\notin S$ replaced by a learned mask embedding. |

---

### Four networks and their roles

**Posterior network** — $q_\phi$ (trained; used during training only)

$$
q_\phi(z_t \mid x_t, a, t) = \mathcal{N}\!\bigl(z_t;\;\mu_q(h_{\text{post},t}),\;\sigma_q^2(h_{\text{post},t})\bigr)
$$

`posterior_net` (GaussianGRU): takes $h_{\text{post},t} = [x_t\,;\,\text{cond}_t]$, outputs $\mu_q, \log\sigma_q^2$, then samples $z_t = \mu_q + \sigma_q\cdot\varepsilon$, $\varepsilon\sim\mathcal{N}(0,I)$.  
Called **before** `prior_net` each step so the RNG state is consistent with the original VRNN ordering.

**Prior network** — $p_\theta$ (trained; used at both training and autoregressive inference)

$$
p_\theta(z_t \mid x_{<t}, a, t) = \mathcal{N}\!\bigl(z_t;\;\mu_p(h_{\text{prior},t}),\;\sigma_p^2(h_{\text{prior},t})\bigr)
$$

`prior_net` (GaussianGRU): takes $h_{\text{prior},t} = [\text{prior\_vec}_t\,;\,\text{cond}_t]$, outputs $\mu_p, \log\sigma_p^2$.  
During training, $z_t$ comes from the posterior; KL(q∥p) drives the prior to match it over time (VRNN objective, Chung et al. 2015).

**Decoder** — $p_\theta$ reconstruction (trained; used at training and inference)

$$
p_\theta(x_t \mid z_t, x_{<t}, a, t)
$$

`decoder` (DecoderGRULie): takes $h_{\text{dec},t} = [h_{\text{prior},t}\,;\,z_t]$, outputs $\hat{x}_t$.  
The Lie-algebra head bounds joint-rotation parameters to $(-\pi,\pi]$ via a two-stage $\tanh$ on all axes except the root translation (first 3 dims), providing a smooth continuous representation of SO(3).

**Masked encoder** — $r_\psi$ (trained jointly via KL-QR; used at SHAP inference)

$$
r_\psi(z_t \mid x_{S,t}, a, t) = \sum_{k=1}^{K} w_k\,\mathcal{N}\!\bigl(z_t;\;\mu_k(h_{\text{masked},t}),\;\sigma_k^2(h_{\text{masked},t})\bigr)
$$

`masked_encoder` (MaskedGaussianGRU + GaussianMixtureHead): takes $h_{\text{masked},t} = [x_{S,t}\,;\,\text{cond}_t]$ where masked positions are replaced by a learned per-joint embedding (optionally time-conditioned when `use_time_mask=True`). Outputs a $K$-component Gaussian mixture. At SHAP inference the component index is **fixed once per sequence** (selected by mixture weights at $t=0$) so the perturbation stays in one mode and avoids inter-frame jitter.

---

### Training loss

The loss is accumulated over all non-skipped timesteps $t = 0,\ldots,T{-}1$:

$$
\mathcal{L} \;=\; \underbrace{\bigl\|x_t - \hat{x}_t\bigr\|^2}_{\text{reconstruction (MSE)}}
\;+\;\lambda_{\text{kld}}\underbrace{D_{\text{KL}}\!\bigl(q_\phi(z_t\mid x_t,a,t)\;\|\;p_\theta(z_t\mid x_{<t},a,t)\bigr)}_{\text{smooth latent space}}
\;+\;\lambda_{\text{qr}}\underbrace{D_{\text{KL}}\!\bigl(q_\phi(z_t\mid x_t,a,t)\;\|\;r_\psi(z_t\mid x_{S,t},a,t)\bigr)}_{\text{on-manifold perturbations (KL-QR, Monte Carlo)}}
$$

The KL-QR term $\lambda_{\text{qr}}\,D_{\text{KL}}(q_\phi\,\|\,r_\psi)$ is unique to ManifoldSHAP: it regularises $r_\psi$ to stay close to $q_\phi$, ensuring that samples drawn from the masked encoder at SHAP time stay on the manifold of plausible human poses. Without this term the masked encoder receives no gradient and produces broken skeletons.

---

### Architecture diagram

```mermaid
flowchart TD
    XT["x_t  ground-truth pose  BxD"]
    XST["x_S_t  coalition-masked pose\nnon-S joints replaced by learned embed"]
    COND["cond_t = concat(action_onehot, t/(T-1))"]
    PVEC["prior_vec\n0 at t=0; prev reconstruction thereafter"]

    subgraph POST ["Posterior network  q  -  GaussianGRU"]
        hPost["h_post = concat(x_t, cond)"]
        postGRU["posterior_net"]
        muQ["mu_q, logvar_q"]
        zSamp["z_t = mu_q + sigma_q * eps,  eps ~ N(0,I)"]
        hPost --> postGRU --> muQ
        postGRU --> zSamp
    end

    subgraph PRIOR ["Prior network  p  -  GaussianGRU"]
        hPrior["h_prior = concat(prior_vec, cond)"]
        priorGRU["prior_net"]
        muP["mu_p, logvar_p"]
        hPrior --> priorGRU --> muP
    end

    subgraph DEC ["Decoder  -  DecoderGRULie"]
        hDec["h_dec = concat(h_prior, z_t)"]
        decGRU["decoder"]
        xHat["x_hat_t  reconstructed pose  BxD"]
        hDec --> decGRU --> xHat
    end

    subgraph MENC ["Masked encoder  r  -  MaskedGaussianGRU"]
        maskGRU["masked_encoder"]
        gmmOut["GMM: w_k, mu_k, sigma_k  (K components)"]
        maskGRU --> gmmOut
    end

    subgraph LOSS ["Training loss  (summed over T steps)"]
        lMSE["MSE(x_hat_t, x_t)  reconstruction"]
        lKLD["KL-VAE:  lambda_kld * KL(q, p)"]
        lQR["KL-QR:  lambda_qr * KL(q, r)"]
        lTot["L = MSE + KL-VAE + KL-QR"]
        lMSE --> lTot
        lKLD --> lTot
        lQR --> lTot
    end

    XT --> hPost
    COND --> hPost
    PVEC --> hPrior
    COND --> hPrior
    hPrior --> hDec
    zSamp --> hDec
    XST --> maskGRU
    COND --> maskGRU
    xHat --> lMSE
    XT --> lMSE
    muQ --> lKLD
    muP --> lKLD
    muQ --> lQR
    gmmOut --> lQR

    xHat -. "autoregressive: prior_vec = x_hat_t" .-> PVEC
    XT -. "teacher-forced: prior_vec = x_t" .-> PVEC
```

---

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

**Step 3: Assess perturbation quality**

Before running SHAP, verify the LieVAE is producing sensible perturbations (see [Perturbation Quality Assessment](#perturbation-quality-assessment) below):

```bash
python analysis/perturbation_quality/run_quality.py \
  --checkpoint work_dir/lie_vae_h36m_shap/checkpoints/best_checkpoint_h36m.pth \
  --dataset h36m --data-path data/h36m/h36m \
  --n-sequences 50 --n-samples 10
```

**Step 4: Run LOO SHAP attribution on GGMotion** (see [SHAP on GGMotion](#shap-on-ggmotion) below):

```bash
python analysis/shap_on_ggmotion/run_shap.py \
  --lie-checkpoint work_dir/lie_vae_h36m_shap/checkpoints/best_checkpoint_h36m.pth \
  --dataset h36m --data-path data/h36m/h36m \
  --n-sequences 100 --n-samples 10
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

A recurrent VRNN-style VAE with four learned networks (see full math and training diagram in [Model section](#model-lie-vae--notation-and-math) above):

| Network | Class | Role |
|---------|-------|------|
| `posterior_net` | `GaussianGRU` | Encodes $q_\phi(z_t\mid x_t, a, t)$ — full observed frame |
| `prior_net` | `GaussianGRU` | Encodes $p_\theta(z_t\mid x_{<t}, a, t)$ — causal context only |
| `decoder` | `DecoderGRULie` | Decodes $p_\theta(x_t\mid z_t, x_{<t}, a, t)$ with Lie-algebra rotation bounds |
| `masked_encoder` | `MaskedGaussianGRU` | Encodes $r_\psi(z_t\mid x_{S,t}, a, t)$ — partially observed frame for SHAP |

**Lie-algebra decoder**: joint rotations are parameterised as axis-angle vectors in $\mathfrak{so}(3)$, bounded to $(-\pi,\pi]$ by a two-stage $\tanh$ applied in `DecoderGRULie`. The root joint's 3D translation passes through unchanged (no rotation constraint). This prevents gimbal lock and ensures smooth interpolation.

**KL-QR regularisation**: during training, a batch of random body-part / temporal coalitions is sampled and the masked encoder is run alongside the posterior. The term $\lambda_{\text{qr}}\,D_{\text{KL}}(q_\phi \| r_\psi)$ backpropagates gradients into `masked_encoder` and teaches it to stay close to the full-observation posterior — a prerequisite for on-manifold SHAP perturbations.

**Key hyperparameters**:
- `latent_dim` (L): size of $z_t$; 20–48 works well across datasets
- `lambda_kld`: weight on KL(q∥p); regularises the latent space (0.001–0.1)
- `lambda_kl_qr`: weight on KL(q∥r); controls perturbation quality (0.005–0.05)
- `tf_ratio`: fraction of batches using model prediction as autoregressive context (0.5–0.7)

## Project Structure

```
manifoldshap/
├── analysis/
│   ├── perturbation_quality/
│   │   ├── metrics.py               # drift / fidelity / diversity metrics
│   │   └── run_quality.py           # CLI: assess LieVAE perturbation quality
│   └── shap_on_ggmotion/
│       ├── ggmotion.py              # load_ggmotion + predict_mpjpe
│       └── run_shap.py              # CLI: LOO SHAP attribution on GGMotion
├── manifoldshap/
│   ├── loaders/ggmotion/
│   │   └── ggmotion_input_wrapper.py  # SHAP wrapper (CRITICAL)
│   ├── models/
│   │   ├── lie_vae.py               # Core Lie VAE implementation
│   │   └── lie_vae_lightning.py     # PyTorch Lightning wrapper
│   ├── perturbations/
│   │   ├── body_parts.py            # Body part definitions (H36M, CMU, 3DPW)
│   │   └── coalition.py             # Coalition-based masking utilities
│   ├── analysis/
│   │   └── drift_utils.py           # compute_drift / reshape_to_joints helpers
│   └── visualization/
│       ├── skeleton_viz.py          # Skeleton plotting
│       └── perturbation_viz.py      # generate_manifold_perturbation helpers
├── train/
│   └── train_lie_vae.py             # Universal training + DDP script
├── configs/
│   ├── lie_vae_h36m_shap.yaml       # H36M SHAP config
│   ├── lie_vae_3dpw_shap.yaml       # 3DPW SHAP config
│   └── lie_vae_cmu_shap.yaml        # CMU SHAP config
├── sweeps/
│   ├── sweep_lie_vae_h36m_shap.yaml
│   ├── sweep_lie_vae_3dpw_shap.yaml
│   └── sweep_lie_vae_cmu_shap.yaml
├── results/                         # auto-created by analysis scripts
│   ├── perturbation_quality/
│   │   ├── h36m/quality_metrics.csv
│   │   └── h36m/quality_summary.png
│   └── shap_on_ggmotion/
│       ├── h36m/shap_attributions.csv
│       └── h36m/shap_summary.png
├── work_dir/                        # checkpoints, visualisations, wandb
│   ├── lie_vae_h36m_shap/checkpoints/best_checkpoint_h36m.pth
│   ├── lie_vae_cmu_shap/checkpoints/best_checkpoint_cmu.pth
│   └── lie_vae_3dpw_shap/checkpoints/best_checkpoint_3dpw.pth
└── tests/
    ├── test_perturbation_quality.py # 18 unit tests for metrics.py
    ├── test_ggmotion_loader.py      # 13 unit + integration tests for ggmotion.py
    └── conftest.py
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

### SHAP Inference Pipeline

At inference time only `masked_encoder` and `decoder` are active. The posterior and prior networks are not used.

```mermaid
flowchart TD
    X["x = (x_1, ..., x_T)  original T-frame sequence  TxD"]
    S["Coalition S  e.g. left_arm, right_leg, upper_body"]
    A["action label  a"]

    X --> MASK["masking: non-S joints set to sentinel -1"]
    S --> MASK
    MASK --> XS["x_S = (x_S_1, ..., x_S_T)  partially observed"]

    A --> COND2["cond_t = concat(action, t/(T-1))"]

    XS --> EMBED["MaskEmbedding\nsentinel -1 values -> learned per-joint token\n(optionally time-conditioned)"]
    EMBED --> MENCGRU["masked_encoder  MaskedGaussianGRU\nautoregressively over T frames"]
    COND2 --> MENCGRU

    MENCGRU --> GMMPARAMS["GMM params: w_k, mu_k, sigma_k  (K components)"]
    GMMPARAMS --> FIXCOMP["fix component k* = argmax(w_k) at t=0\nfor temporal coherence across frames"]
    FIXCOMP --> ZSAMP["z_t ~ N(mu_k*, sigma_k*)  per frame"]

    ZSAMP --> DEC2["decoder  DecoderGRULie\nautoregressive prior_vec from prev frame"]
    DEC2 --> FRAME["x_hat_S_t  perturbed pose frame"]
    FRAME --> STACK["stack over T frames"]
    STACK --> XHATS["x_hat_S  on-manifold perturbed sequence  TxD\nrealistic human motion with coalition S replaced"]

    X --> GGMORIG["GGMotion(x)  baseline\nMPJPE_orig"]
    XHATS --> GGMPERT["GGMotion(x_hat_S)  perturbed\nMPJPE_S"]

    GGMORIG --> SHAPVAL["delta_MPJPE = MPJPE_S - MPJPE_orig\nSHAP contribution of coalition S\npositive = GGMotion depends on S"]
    GGMPERT --> SHAPVAL
```

For full Shapley values, the above is repeated over all $2^{|\text{features}|}$ coalitions (or sampled subsets for Monte Carlo estimation), and the Shapley formula weights the marginal contributions.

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

---

## Perturbation Quality Assessment

> `analysis/perturbation_quality/`

Before using LieVAE perturbations for SHAP attribution it is essential to
verify that the masked encoder is working correctly.  Three complementary
metrics characterise each body-part perturbation:

| Metric | What it measures | Good sign |
|--------|-----------------|-----------|
| **Drift** (masked joints) | How far the masked joints move from the original | Non-trivial positive value |
| **Fidelity error** (unmasked joints) | How well the non-masked joints are preserved | Small — ideally near zero |
| **Diversity** | Mean pairwise distance between stochastic draws | Positive — confirms GMM is explored |

A healthy model has **drift > fidelity** (perturbations are meaningful but
context is preserved) and **diversity > 0** (the GMM posterior is not collapsed).

### Usage

```bash
python analysis/perturbation_quality/run_quality.py \
  --checkpoint work_dir/lie_vae_h36m_shap/checkpoints/best_checkpoint_h36m.pth \
  --dataset    h36m \
  --data-path  data/h36m/h36m \
  --n-sequences 50 \
  --n-samples   10 \
  --output      results/
```

**Other datasets** — replace `--dataset` and `--data-path`:

```bash
# CMU
python analysis/perturbation_quality/run_quality.py \
  --checkpoint work_dir/lie_vae_cmu_shap/checkpoints/best_checkpoint_cmu.pth \
  --dataset cmu --data-path data/cmu

# 3DPW
python analysis/perturbation_quality/run_quality.py \
  --checkpoint work_dir/lie_vae_3dpw_shap/checkpoints/best_checkpoint_3dpw.pth \
  --dataset 3dpw --data-path data/3DPW
```

**Smoke test** (completes in seconds, no GPU required):

```bash
python analysis/perturbation_quality/run_quality.py \
  --checkpoint work_dir/lie_vae_h36m_shap/checkpoints/best_checkpoint_h36m.pth \
  --dataset h36m --data-path data/h36m/h36m \
  --n-sequences 5 --n-samples 2
```

### Outputs

Saved to `results/perturbation_quality/{dataset}/`:

```
results/perturbation_quality/h36m/
├── quality_metrics.csv     # one row per (seq_idx, body_part)
└── quality_summary.png     # grouped bar chart: drift / fidelity / diversity
```

The CSV has columns `seq_idx, part, drift, fidelity, diversity`.

### Interpreting Results

Example output for H36M (`best_checkpoint_h36m.pth`, n=5 sequences):

```
Body Part            Drift     Fidelity   Diversity
--------------------------------------------------
left_arm            0.9591      0.2475      0.3342
right_arm           0.7080      0.2747      0.2662
right_leg           0.5705      0.2708      0.3643
left_leg            0.3659      0.2783      0.2686
head                0.3865      0.2873      0.2025
spine               0.1384      0.2975      0.0782
```

- Arms have the **highest drift**: they span a wide range of motion so the
  masked encoder samples diverse alternatives.
- **Fidelity errors are consistent** (~0.27): the decoder preserves
  non-masked joints regardless of which body part was masked.
- **Spine diversity is low** (~0.08): the spine is tightly constrained by
  the prior — expected behaviour.

### Diagnosing Problems

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Drift ≈ 0 for all parts | Masked encoder ignores mask | Increase `lambda_kl_qr` in config |
| Fidelity > Drift | Decoder corrupts context joints | Decrease `lambda_kl_qr` or increase `lambda_kld` |
| Diversity ≈ 0 | GMM mode collapse | Increase `num_components` or reduce `latent_dim` |

### Python API

```python
from analysis.perturbation_quality.metrics import evaluate_body_part
import torch

results = evaluate_body_part(
    model, x, y_onehot,
    part_name="left_arm",
    dataset="h36m",
    device=torch.device("cuda"),
    n_samples=10,
)
# {"drift": 0.96, "fidelity": 0.25, "diversity": 0.33}
```

---

## SHAP on GGMotion

> `analysis/shap_on_ggmotion/`

This module runs **Leave-One-Out (LOO) SHAP attribution**: for each body part
we measure how much masking it increases GGMotion's prediction error (ΔMPJPE).

```
ΔMPJPE = mean_MPJPE(perturbed input) − MPJPE(original input)
```

A large positive ΔMPJPE means that body part is *important* to GGMotion — the
model relies on those joints to predict future poses.

### Prerequisites

- A trained LieVAE checkpoint (`best_checkpoint_{dataset}.pth`)
- GGMotion cloned to `../GGMotion` (or `/home/papillon/code/GGMotion`)
- **CUDA GPU** — GGMotion's `cosine_embedding` unconditionally calls `.cuda()`

### Usage

```bash
python analysis/shap_on_ggmotion/run_shap.py \
  --lie-checkpoint work_dir/lie_vae_h36m_shap/checkpoints/best_checkpoint_h36m.pth \
  --dataset        h36m \
  --data-path      data/h36m/h36m \
  --n-sequences    100 \
  --n-samples      10  \
  --output         results/
```

The script auto-discovers the GGMotion experiment directory from
`../GGMotion/exp/{dataset}_short_best/`.  Override with `--ggmotion-dir` if
your layout differs:

```bash
python analysis/shap_on_ggmotion/run_shap.py \
  --lie-checkpoint work_dir/lie_vae_cmu_shap/checkpoints/best_checkpoint_cmu.pth \
  --dataset cmu \
  --data-path data/cmu \
  --ggmotion-dir /custom/path/GGMotion/exp/cmu_short_best
```

**Smoke test** (~30 s on a single GPU):

```bash
python analysis/shap_on_ggmotion/run_shap.py \
  --lie-checkpoint work_dir/lie_vae_h36m_shap/checkpoints/best_checkpoint_h36m.pth \
  --dataset h36m --data-path data/h36m/h36m \
  --n-sequences 10 --n-samples 2
```

### Outputs

Saved to `results/shap_on_ggmotion/{dataset}/`:

```
results/shap_on_ggmotion/h36m/
├── shap_attributions.csv    # one row per (seq_idx, body_part)
└── shap_summary.png         # ranked bar chart: mean ΔMPJPE per body part
```

The CSV has columns `seq_idx, part, baseline_mpjpe, mean_perturbed_mpjpe, delta_mpjpe`.

### Interpreting Results

Example output for H36M (n=10 sequences, n_samples=2):

```
--- LOO SHAP Summary (ΔMPJPE in mm, higher = more important) ---
Body Part            Mean ΔMPJPE       Std
--------------------------------------------
right_arm                +136.01     33.54
left_arm                 +121.56     39.80
right_leg                +101.64     22.87
head                      +91.31     27.78
spine                     +86.61     20.72
left_leg                  +84.93     23.30
```

**Reading the table:**

- A large positive ΔMPJPE means masking that body part substantially increases
  GGMotion's prediction error → the model *depends* on those joints.
- Arms rank highest because arm motion carries strong temporal context
  even in action-unconditional prediction.
- The `baseline_mpjpe` column lets you cross-check: on difficult sequences
  (high baseline) the absolute ΔMPJPE values will naturally be lower.
- Increase `--n-sequences` (≥100) and `--n-samples` (≥10) for publication results.

### Scale Conversion

LieVAE is trained with `scale=100` (positions in units of 10 mm); GGMotion
uses `scale=1000` (positions in metres).  The script handles this automatically:

```
ggmotion_input = denorm(x_lie) × (lie_scale / gg_scale) = denorm(x_lie) × 0.1
```

MPJPE is always reported in **millimetres** (GGMotion's convention).

### Python API

```python
from analysis.shap_on_ggmotion.ggmotion import load_ggmotion, predict_mpjpe
import torch

device = torch.device("cuda")   # REQUIRED — GGMotion needs CUDA

meta = load_ggmotion("h36m", "data/h36m/h36m", device)
# meta keys: model, scale, input_n, output_n, dim_used,
#            num_joints_full, dataset_type, dataset

input_seq, _, all_seq = meta["dataset"][0]   # GGMotion scale, numpy arrays
mpjpe = predict_mpjpe(
    meta,
    torch.from_numpy(input_seq).float(),
    torch.from_numpy(all_seq).float(),
    device,
)
print(f"MPJPE: {mpjpe:.1f} mm")
```

---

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
# All tests (31 total as of this writing)
conda run -n manifoldshap python -m pytest tests/ -v

# Perturbation quality metrics (18 tests, no GPU or data needed)
pytest tests/test_perturbation_quality.py -v

# GGMotion loader (8 unit + 5 integration tests)
# Integration tests auto-skip if CUDA/data not available
pytest tests/test_ggmotion_loader.py -v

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
