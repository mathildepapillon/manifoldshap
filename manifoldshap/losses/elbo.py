"""ELBO Loss functions for ManifoldSHAP VAE training.

This module implements the loss functions based on the paper
"Shapley explainability on the data manifold" (Frye et al., 2021).

The unsupervised objective is: L = L_0 + β * L_reg

Where:
    L_0 = E[log p_θ(x'|z)] - D_KL(q_φ(z|x') || r_ψ(z|x_S))
    L_reg = -D_KL(q_φ(z|x) || p(z))  where p(z) = N(0, I)
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """Reparameterization trick for sampling from diagonal Gaussian.
    
    z = μ + σ * ε, where ε ~ N(0, I)
    
    Args:
        mu: Mean of the distribution, shape (B, latent_dim).
        log_var: Log variance of the distribution, shape (B, latent_dim).
    
    Returns:
        Sampled latent vectors of shape (B, latent_dim).
    """
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mu + eps * std


def gaussian_nll(
    x: torch.Tensor,
    x_recon: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Gaussian negative log-likelihood for reconstruction loss with optional masking.
    
    Assumes unit variance for the output distribution:
        -log p_θ(x|z) = 0.5 * ||x - x_recon||^2 + const
    
    Args:
        x: Original input of shape (B, C, T, V, M).
        x_recon: Reconstructed output of shape (B, C, T, V, M).
        mask: Optional boolean mask of shape (B, T). If provided, only compute
              loss on frames where mask=True (ACTOR-style masking).
        reduction: Reduction method ('mean', 'sum', 'none').
    
    Returns:
        Reconstruction loss.
    """
    if mask is not None:
        # ACTOR-style masked loss: only compute on valid frames
        # Permute to (B, T, C, V, M) then apply mask
        B, C, T, V, M = x.shape
        x_permuted = x.permute(0, 2, 1, 3, 4)  # (B, T, C, V, M)
        x_recon_permuted = x_recon.permute(0, 2, 1, 3, 4)
        
        # Expand mask to match all dimensions: (B, T) -> (B, T, C, V, M)
        mask_expanded = mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # (B, T, 1, 1, 1)
        mask_expanded = mask_expanded.expand(-1, -1, C, V, M)  # (B, T, C, V, M)
        
        # Extract only valid (masked) frames
        x_masked = x_permuted[mask_expanded].view(-1)
        x_recon_masked = x_recon_permuted[mask_expanded].view(-1)
        
        # Compute MSE only on valid frames
        mse = F.mse_loss(x_recon_masked, x_masked, reduction=reduction)
    else:
        # No masking - compute on all frames
        mse = F.mse_loss(x_recon, x, reduction='none')
        
        if reduction == "mean":
            return mse.mean()
        elif reduction == "sum":
            return mse.sum()
        else:
            return mse
    
    return mse


def kl_divergence_standard_normal(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """KL divergence between diagonal Gaussian and standard normal.
    
    D_KL(q(z|x) || p(z)) where q(z|x) = N(μ, σ²) and p(z) = N(0, I)
    
    = 0.5 * Σ(μ² + σ² - 1 - log(σ²))
    
    Args:
        mu: Mean of q(z|x), shape (B, latent_dim).
        log_var: Log variance of q(z|x), shape (B, latent_dim).
        reduction: Reduction method ('mean', 'sum', 'batch').
    
    Returns:
        KL divergence value.
    """
    # KL = 0.5 * (mu^2 + var - 1 - log_var)
    kl = 0.5 * (mu.pow(2) + log_var.exp() - 1 - log_var)
    
    if reduction == "mean":
        return kl.mean()
    elif reduction == "sum":
        return kl.sum()
    elif reduction == "batch":
        return kl.sum(dim=-1).mean()  # Sum over latent, mean over batch
    else:
        return kl


def kl_gaussian_mixture(
    mu_q: torch.Tensor,
    log_var_q: torch.Tensor,
    weights_r: torch.Tensor,
    mus_r: torch.Tensor,
    log_vars_r: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """KL divergence between diagonal Gaussian and Gaussian mixture.
    
    D_KL(q_φ(z|x) || r_ψ(z|x_S))
    
    where q_φ is a diagonal Gaussian N(μ_q, σ_q²) and r_ψ is a Gaussian
    mixture Σ_j w_j N(μ_j, σ_j²).
    
    Since this KL has no closed form, we use a Monte Carlo estimate:
        D_KL ≈ E_q[log q(z) - log r(z)]
    
    Args:
        mu_q: Mean of q, shape (B, D).
        log_var_q: Log variance of q, shape (B, D).
        weights_r: Mixture weights, shape (B, K).
        mus_r: Mixture means, shape (B, K, D).
        log_vars_r: Mixture log variances, shape (B, K, D).
        reduction: Reduction method ('mean', 'sum', 'batch').
    
    Returns:
        Estimated KL divergence.
    """
    B, D = mu_q.shape
    K = weights_r.shape[1]
    
    # Sample from q
    z = reparameterize(mu_q, log_var_q)  # (B, D)
    
    # Log probability under q: log N(z; μ_q, σ_q²)
    log_q = -0.5 * (
        D * torch.log(torch.tensor(2.0 * torch.pi, device=z.device))
        + log_var_q.sum(dim=-1)
        + ((z - mu_q).pow(2) / log_var_q.exp()).sum(dim=-1)
    )  # (B,)
    
    # Log probability under r (Gaussian mixture)
    # log r(z) = log Σ_j w_j N(z; μ_j, σ_j²)
    z_expanded = z.unsqueeze(1)  # (B, 1, D)
    
    # Log probability for each component
    log_probs_r = -0.5 * (
        D * torch.log(torch.tensor(2.0 * torch.pi, device=z.device))
        + log_vars_r.sum(dim=-1)  # (B, K)
        + ((z_expanded - mus_r).pow(2) / log_vars_r.exp()).sum(dim=-1)  # (B, K)
    )  # (B, K)
    
    # Log-sum-exp for mixture
    log_weights = torch.log(weights_r + 1e-10)  # (B, K)
    log_r = torch.logsumexp(log_weights + log_probs_r, dim=-1)  # (B,)
    
    # KL estimate
    kl = log_q - log_r  # (B,)
    
    if reduction == "mean":
        return kl.mean()
    elif reduction == "sum":
        return kl.sum()
    elif reduction == "batch":
        return kl.mean()
    else:
        return kl


def compute_elbo_loss(
    x: torch.Tensor,
    x_S: torch.Tensor,
    vae: nn.Module,
    coalition_mask: Optional[torch.Tensor] = None,
    temporal_mask: Optional[torch.Tensor] = None,
    beta: float = 0.5,
    return_components: bool = False,
) -> torch.Tensor:
    """Compute the full ELBO loss for ManifoldSHAP VAE with optional masking.
    
    L = L_0 + β * L_reg
    
    Where:
        L_0 = -E[log p_θ(x'|z)] + D_KL(q_φ(z|x') || r_ψ(z|x_S))
        L_reg = D_KL(q_φ(z|x) || p(z))
    
    Note: We minimize the negative ELBO, so we flip signs.
    
    Args:
        x: Full input sequence of shape (B, C, T, V, M).
        x_S: Masked input sequence of shape (B, C, T, V, M).
        vae: ManifoldVAE model.
        coalition_mask: Optional boolean mask of shape (B, T, V, M) for coalition
                       (body parts). Passed to masked encoder for SHAP.
        temporal_mask: Optional boolean mask of shape (B, T). If provided, only 
                      compute reconstruction loss on frames where mask=True (ACTOR-style).
        beta: Weight for KL regularization term. Default: 0.5.
        return_components: If True, return individual loss components.
    
    Returns:
        Total loss (negative ELBO), or dict of components if return_components=True.
    """
    # Forward pass with both full and masked sequences
    outputs = vae.forward_with_masked(x, x_S, coalition_mask)
    
    x_recon = outputs["x_recon"]
    mu_q = outputs["mu_q"]
    log_var_q = outputs["log_var_q"]
    weights_r = outputs["weights_r"]
    mus_r = outputs["mus_r"]
    log_vars_r = outputs["log_vars_r"]
    
    # Reconstruction loss: -E[log p_θ(x|z)]
    # Apply temporal_mask if provided (ACTOR-style)
    recon_loss = gaussian_nll(x, x_recon, mask=temporal_mask, reduction="mean")
    
    # KL between q_φ and r_ψ: D_KL(q_φ(z|x) || r_ψ(z|x_S))
    kl_qr = kl_gaussian_mixture(
        mu_q, log_var_q,
        weights_r, mus_r, log_vars_r,
        reduction="mean"
    )
    
    # KL regularization: D_KL(q_φ(z|x) || p(z))
    kl_reg = kl_divergence_standard_normal(mu_q, log_var_q, reduction="batch")
    
    # Total loss: L = recon_loss + kl_qr + beta * kl_reg
    # This is equivalent to minimizing -ELBO
    total_loss = recon_loss + kl_qr + beta * kl_reg
    
    if return_components:
        return {
            "loss": total_loss,
            "recon_loss": recon_loss,
            "kl_qr": kl_qr,
            "kl_reg": kl_reg,
        }
    
    return total_loss


class ELBOLoss(nn.Module):
    """ELBO Loss module for ManifoldSHAP VAE training.
    
    Encapsulates the full loss computation with configurable beta.
    
    Args:
        beta: Weight for KL regularization term. Default: 0.5.
    
    Example:
        >>> loss_fn = ELBOLoss(beta=0.5)
        >>> loss = loss_fn(x, x_S, vae)
    """
    
    def __init__(self, beta: float = 0.5):
        super().__init__()
        self.beta = beta
    
    def forward(
        self,
        x: torch.Tensor,
        x_S: torch.Tensor,
        vae: nn.Module,
        mask: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> torch.Tensor:
        """Compute ELBO loss.
        
        Args:
            x: Full input sequence of shape (B, C, T, V, M).
            x_S: Masked input sequence of shape (B, C, T, V, M).
            vae: ManifoldVAE model.
            mask: Optional boolean mask.
            return_components: If True, return loss components.
        
        Returns:
            Total loss or dict of components.
        """
        return compute_elbo_loss(
            x, x_S, vae, mask,
            beta=self.beta,
            return_components=return_components,
        )


def compute_mse_metric(
    vae: nn.Module,
    x: torch.Tensor,
    x_S: torch.Tensor,
    coalition_mask: Optional[torch.Tensor] = None,
    temporal_mask: Optional[torch.Tensor] = None,
    num_samples: int = 10,
) -> torch.Tensor:
    """Compute MSE metric for evaluating the learned value function.
    
    MSE = E_x E_S E_y |f_y(x) - v̂(S)|²
    
    This simplified version measures how well the VAE reconstructs from
    masked inputs:
        MSE ≈ E[||x - x'||²] where x' ~ p̂(x'|x_S)
    
    Args:
        vae: Trained ManifoldVAE model.
        x: Full input sequence of shape (B, C, T, V, M).
        x_S: Masked input sequence of shape (B, C, T, V, M).
        coalition_mask: Optional boolean mask of shape (B, T, V, M) for coalition.
        temporal_mask: Optional boolean mask of shape (B, T) for valid frames.
        num_samples: Number of samples from masked encoder.
    
    Returns:
        MSE metric value.
    """
    vae.eval()
    
    with torch.no_grad():
        mse_total = 0.0
        
        for _ in range(num_samples):
            # Sample z from masked encoder
            z = vae.masked_encoder.sample(x_S, coalition_mask)
            # Decode to get x'
            x_prime = vae.decoder(z)
            # Compute MSE (optionally only on valid frames)
            if temporal_mask is not None:
                mse = gaussian_nll(x, x_prime, mask=temporal_mask, reduction="mean")
            else:
                mse = F.mse_loss(x_prime, x, reduction="mean")
            mse_total += mse
        
        mse_avg = mse_total / num_samples
    
    return mse_avg


# ============================================================================
# Action-Conditioned Loss Functions (for ACTOR VAE)
# ============================================================================


def compute_elbo_loss_with_actions(
    x: torch.Tensor,
    x_S: torch.Tensor,
    y: torch.Tensor,
    vae: nn.Module,
    coalition_mask: Optional[torch.Tensor] = None,
    temporal_mask: Optional[torch.Tensor] = None,
    beta: float = 0.00001,
    return_components: bool = False,
) -> torch.Tensor:
    """Compute ELBO loss for action-conditioned ManifoldSHAP VAE (ACTOR).
    
    Same as compute_elbo_loss but includes action labels y for action conditioning.
    
    L = L_0 + β * L_reg
    
    Where:
        L_0 = -E[log p_θ(x'|z, y)] + D_KL(q_φ(z|x', y) || r_ψ(z|x_S, y))
        L_reg = D_KL(q_φ(z|x, y) || p(z))
    
    Args:
        x: Full input sequence of shape (B, C, T, V, M).
        x_S: Masked input sequence of shape (B, C, T, V, M).
        y: Action labels of shape (B,) with values in [0, num_classes-1].
        vae: ActorVAE model.
        coalition_mask: Optional boolean mask of shape (B, T, V, M) for coalition.
        temporal_mask: Optional boolean mask of shape (B, T) for valid frames.
        beta: Weight for KL regularization term. Default: 0.00001 (ACTOR uses 1e-5).
        return_components: If True, return individual loss components.
    
    Returns:
        Total loss (negative ELBO), or dict of components if return_components=True.
    """
    # Forward pass with action conditioning
    outputs = vae.forward_with_masked(x, x_S, y, coalition_mask, temporal_mask)
    
    x_recon = outputs["x_recon"]
    mu_q = outputs["mu_q"]
    log_var_q = outputs["log_var_q"]
    weights_r = outputs["weights_r"]
    mus_r = outputs["mus_r"]
    log_vars_r = outputs["log_vars_r"]
    
    # Reconstruction loss: -E[log p_θ(x|z, y)]
    recon_loss = gaussian_nll(x, x_recon, mask=temporal_mask, reduction="mean")
    
    # KL between q_φ and r_ψ: D_KL(q_φ(z|x, y) || r_ψ(z|x_S, y))
    kl_qr = kl_gaussian_mixture(
        mu_q, log_var_q,
        weights_r, mus_r, log_vars_r,
        reduction="mean"
    )
    
    # KL regularization: D_KL(q_φ(z|x, y) || p(z))
    kl_reg = kl_divergence_standard_normal(mu_q, log_var_q, reduction="batch")
    
    # Total loss
    total_loss = recon_loss + kl_qr + beta * kl_reg
    
    if return_components:
        return {
            "loss": total_loss,
            "recon_loss": recon_loss,
            "kl_qr": kl_qr,
            "kl_reg": kl_reg,
        }
    
    return total_loss


def compute_mse_metric_with_actions(
    vae: nn.Module,
    x: torch.Tensor,
    x_S: torch.Tensor,
    y: torch.Tensor,
    coalition_mask: Optional[torch.Tensor] = None,
    temporal_mask: Optional[torch.Tensor] = None,
    num_samples: int = 10,
) -> torch.Tensor:
    """Compute MSE metric for action-conditioned VAE (ACTOR).
    
    Same as compute_mse_metric but includes action labels y.
    
    Args:
        vae: Trained ActorVAE model.
        x: Full input sequence of shape (B, C, T, V, M).
        x_S: Masked input sequence of shape (B, C, T, V, M).
        y: Action labels of shape (B,).
        coalition_mask: Optional boolean mask of shape (B, T, V, M) for coalition.
        temporal_mask: Optional boolean mask of shape (B, T) for valid frames.
        num_samples: Number of samples from masked encoder.
    
    Returns:
        MSE metric value.
    """
    vae.eval()
    
    with torch.no_grad():
        mse_total = 0.0
        
        for _ in range(num_samples):
            # Sample z from action-conditioned masked encoder
            z = vae.masked_encoder.sample(x_S, y, coalition_mask)
            
            # Decode with action conditioning
            lengths = None
            if temporal_mask is not None:
                lengths = temporal_mask.sum(dim=1)
            x_prime = vae.decoder(z, y, temporal_mask, lengths)
            
            # Compute MSE
            if temporal_mask is not None:
                mse = gaussian_nll(x, x_prime, mask=temporal_mask, reduction="mean")
            else:
                mse = F.mse_loss(x_prime, x, reduction="mean")
            mse_total += mse
        
        mse_avg = mse_total / num_samples
    
    return mse_avg


class ELBOLossWithActions(nn.Module):
    """ELBO Loss module for action-conditioned VAE training (ACTOR).
    
    Args:
        beta: Weight for KL regularization term. Default: 0.00001 (ACTOR uses 1e-5).
    
    Example:
        >>> loss_fn = ELBOLossWithActions(beta=0.00001)
        >>> loss = loss_fn(x, x_S, y, vae)
    """
    
    def __init__(self, beta: float = 0.00001):
        super().__init__()
        self.beta = beta
    
    def forward(
        self,
        x: torch.Tensor,
        x_S: torch.Tensor,
        y: torch.Tensor,
        vae: nn.Module,
        coalition_mask: Optional[torch.Tensor] = None,
        temporal_mask: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> torch.Tensor:
        """Compute action-conditioned ELBO loss.
        
        Args:
            x: Full input sequence of shape (B, C, T, V, M).
            x_S: Masked input sequence of shape (B, C, T, V, M).
            y: Action labels of shape (B,).
            vae: ActorVAE model.
            coalition_mask: Optional boolean mask for coalition.
            temporal_mask: Optional boolean mask for valid frames.
            return_components: If True, return loss components.
        
        Returns:
            Total loss or dict of components.
        """
        return compute_elbo_loss_with_actions(
            x, x_S, y, vae,
            coalition_mask=coalition_mask,
            temporal_mask=temporal_mask,
            beta=self.beta,
            return_components=return_components,
        )
