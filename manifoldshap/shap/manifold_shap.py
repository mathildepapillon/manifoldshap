"""On-manifold Shapley value computation using trained VAE.

This module implements the ManifoldSHAP class for computing Shapley values
that respect the data manifold, as described in:

"Shapley explainability on the data manifold" (Frye et al., 2021)

The key insight is that the trained VAE provides the on-manifold value function:
    v(S) = E_{p(x'|x_S)}[f_y(x')] ≈ E_{p̂(x'|x_S)}[f_y(x')]

where p̂(x'|x_S) = ∫ p_θ(x'|z) r_ψ(z|x_S) dz is learned by the VAE.
"""

import math
from itertools import combinations
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from ..perturbations import (
    create_coalition_mask,
    apply_mask,
    get_body_part_joints,
    get_feature_group_mask,
    DEFAULT_SPATIAL_FEATURES,
    DEFAULT_TEMPORAL_FEATURES,
)


class ManifoldSHAP:
    """Compute on-manifold Shapley values using a trained VAE.
    
    The VAE's masked encoder r_ψ(z|x_S) and decoder p_θ(x|z) together
    provide an estimate of p(x'|x_S), which defines the on-manifold
    value function v(S) = E[f_y(x') | x_S].
    
    Shapley values are computed via the formula:
        φ_v(i) = Σ_{S ⊆ N\\{i}} [|S|!(n-|S|-1)!/n!] * [v(S∪{i}) - v(S)]
    
    Args:
        vae: Trained ManifoldVAE model.
        classifier: Pretrained classifier (e.g., Hyper-GCN).
        feature_groups: Dict mapping feature names to configuration.
            For spatial features: {'left_arm': {'joints': [4,5,6,7,21,22]}}
            For temporal features: {'frames_0_15': {'frames': range(0,16)}}
        device: Device for computation.
        num_samples: Monte Carlo samples for value function estimation.
    
    Example:
        >>> # Setup
        >>> feature_groups = {
        ...     'left_arm': {'type': 'spatial', 'parts': ['left_arm']},
        ...     'right_arm': {'type': 'spatial', 'parts': ['right_arm']},
        ...     'first_half': {'type': 'temporal', 'frames': list(range(32))},
        ... }
        >>> shap = ManifoldSHAP(vae, classifier, feature_groups, device)
        >>> 
        >>> # Compute Shapley values
        >>> x = torch.randn(1, 3, 64, 25, 2).to(device)  # Single sample
        >>> shapley_values = shap.compute_all_shapley_values(x, target_class=5)
    """
    
    def __init__(
        self,
        vae: nn.Module,
        classifier: nn.Module,
        feature_groups: Dict[str, Dict],
        device: torch.device,
        num_samples: int = 100,
        temporal_frames: int = 64,
        num_joints: int = 25,
        num_persons: int = 2,
    ):
        self.vae = vae
        self.classifier = classifier
        self.feature_groups = feature_groups
        self.device = device
        self.num_samples = num_samples
        self.temporal_frames = temporal_frames
        self.num_joints = num_joints
        self.num_persons = num_persons
        
        # Precompute factorial values for Shapley weights
        self.n_features = len(feature_groups)
        self._factorial_cache = {i: math.factorial(i) for i in range(self.n_features + 1)}
        
        # Set models to eval mode
        self.vae.eval()
        self.classifier.eval()
    
    def _create_coalition_mask(
        self,
        coalition: Set[str],
        batch_size: int,
    ) -> torch.Tensor:
        """Create mask tensor for a coalition of features.
        
        Args:
            coalition: Set of feature names in the coalition.
            batch_size: Batch size.
        
        Returns:
            Boolean mask of shape (B, T, V, M).
        """
        # Start with all False (everything masked)
        mask = torch.zeros(
            batch_size, self.temporal_frames, self.num_joints, self.num_persons,
            dtype=torch.bool, device=self.device
        )
        
        # Enable features in the coalition
        for feature_name in coalition:
            config = self.feature_groups[feature_name]
            
            if config.get('type') == 'spatial':
                # Spatial feature - enable specific joints
                joints = []
                for part in config.get('parts', []):
                    joints.extend(get_body_part_joints(part))
                for j in joints:
                    mask[:, :, j, :] = True
            
            elif config.get('type') == 'temporal':
                # Temporal feature - enable specific frames
                frames = config.get('frames', [])
                for t in frames:
                    mask[:, t, :, :] = True
            
            elif config.get('type') == 'joint':
                # Individual joint feature
                joints = config.get('joints', [])
                for j in joints:
                    mask[:, :, j, :] = True
        
        return mask
    
    @torch.no_grad()
    def value_function(
        self,
        x: torch.Tensor,
        coalition: Set[str],
        target_class: int,
    ) -> float:
        """Compute on-manifold value function v(S) for a coalition.
        
        v(S) = E_{p(x'|x_S)}[f_y(x')] ≈ (1/K) Σ_k f_y(x'_k)
        
        where x'_k ~ p_θ(x|z), z ~ r_ψ(z|x_S)
        
        Args:
            x: Original input sequence (1, C, T, V, M).
            coalition: Set of feature group names to include.
            target_class: Class index y for f_y(x).
        
        Returns:
            Estimated value v(S).
        """
        B = x.shape[0]
        
        # Handle empty coalition (baseline)
        if len(coalition) == 0:
            # Use prior p(z) = N(0, I) for empty coalition
            z = torch.randn(B * self.num_samples, self.vae.latent_dim, device=self.device)
            x_samples = self.vae.decoder(z)
            
            # Get classifier predictions
            output = self.classifier(x_samples)
            # Handle models that return (logits, aux_data) tuples (e.g., Hyper-GCN)
            logits = output[0] if isinstance(output, tuple) else output
            probs = F.softmax(logits, dim=-1)
            values = probs[:, target_class].cpu().numpy()
            
            return float(np.mean(values))
        
        # Handle full coalition
        if len(coalition) == self.n_features:
            # Full sequence - just evaluate directly
            output = self.classifier(x)
            logits = output[0] if isinstance(output, tuple) else output
            probs = F.softmax(logits, dim=-1)
            return float(probs[0, target_class].item())
        
        # Create masked input x_S
        mask = self._create_coalition_mask(coalition, B)
        x_S = apply_mask(x, mask, mask_value=-1.0)
        
        # Sample from VAE's conditional distribution
        values = []
        for _ in range(self.num_samples):
            # Sample z ~ r_ψ(z|x_S)
            z = self.vae.masked_encoder.sample(x_S, mask)
            # Decode x' ~ p_θ(x|z)
            x_prime = self.vae.decoder(z)
            # Get classifier probability f_y(x')
            output = self.classifier(x_prime)
            logits = output[0] if isinstance(output, tuple) else output
            probs = F.softmax(logits, dim=-1)
            values.append(probs[0, target_class].item())
        
        return float(np.mean(values))
    
    def _shapley_weight(self, coalition_size: int) -> float:
        """Compute Shapley weight for a coalition of given size.
        
        weight = |S|!(n-|S|-1)!/n!
        
        Args:
            coalition_size: Size of the coalition |S|.
        
        Returns:
            Shapley weight.
        """
        n = self.n_features
        s = coalition_size
        
        numerator = self._factorial_cache[s] * self._factorial_cache[n - s - 1]
        denominator = self._factorial_cache[n]
        
        return numerator / denominator
    
    def _generate_all_coalitions(
        self,
        features: List[str],
    ) -> List[Set[str]]:
        """Generate all possible coalitions (power set) of features.
        
        Args:
            features: List of feature names.
        
        Returns:
            List of all possible coalitions.
        """
        coalitions = []
        n = len(features)
        
        for r in range(n + 1):
            for combo in combinations(features, r):
                coalitions.append(set(combo))
        
        return coalitions
    
    def compute_shapley_value(
        self,
        x: torch.Tensor,
        feature_name: str,
        target_class: int,
        progress: bool = False,
    ) -> float:
        """Compute Shapley value for a single feature (group).
        
        φ_v(i) = Σ_{S ⊆ N\\{i}} [|S|!(n-|S|-1)!/n!] * [v(S∪{i}) - v(S)]
        
        Args:
            x: Input sequence (1, C, T, V, M).
            feature_name: Name of feature group to compute Shapley value for.
            target_class: Target class for attribution.
            progress: Show progress bar.
        
        Returns:
            Shapley value φ(feature_name).
        """
        other_features = [f for f in self.feature_groups if f != feature_name]
        
        # Generate all coalitions of other features
        coalitions = self._generate_all_coalitions(other_features)
        
        shapley_value = 0.0
        
        iterator = tqdm(coalitions, desc=f'Computing φ({feature_name})') if progress else coalitions
        
        for S in iterator:
            S_set = set(S)
            S_with_i = S_set | {feature_name}
            
            # Compute marginal contribution
            v_with = self.value_function(x, S_with_i, target_class)
            v_without = self.value_function(x, S_set, target_class)
            marginal = v_with - v_without
            
            # Shapley weight
            weight = self._shapley_weight(len(S_set))
            
            shapley_value += weight * marginal
        
        return shapley_value
    
    def compute_all_shapley_values(
        self,
        x: torch.Tensor,
        target_class: int,
        progress: bool = True,
    ) -> Dict[str, float]:
        """Compute Shapley values for all feature groups.
        
        Args:
            x: Input sequence (1, C, T, V, M).
            target_class: Target class for attribution.
            progress: Show progress bar.
        
        Returns:
            Dict mapping feature names to their Shapley values.
        """
        shapley_values = {}
        
        feature_names = list(self.feature_groups.keys())
        iterator = tqdm(feature_names, desc='Computing Shapley values') if progress else feature_names
        
        for feature_name in iterator:
            shapley_values[feature_name] = self.compute_shapley_value(
                x, feature_name, target_class, progress=False
            )
        
        return shapley_values
    
    def compute_shapley_values_batch(
        self,
        x: torch.Tensor,
        target_classes: Optional[List[int]] = None,
        progress: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Compute Shapley values for a batch of samples.
        
        Args:
            x: Input sequences (B, C, T, V, M).
            target_classes: Target classes for each sample. If None, uses
                predicted class.
            progress: Show progress bar.
        
        Returns:
            Dict mapping feature names to arrays of shape (B,).
        """
        B = x.shape[0]
        
        # Get predicted classes if not provided
        if target_classes is None:
            with torch.no_grad():
                output = self.classifier(x)
                logits = output[0] if isinstance(output, tuple) else output
                target_classes = logits.argmax(dim=-1).cpu().numpy().tolist()
        
        # Compute Shapley values for each sample
        all_values = {f: [] for f in self.feature_groups}
        
        sample_iter = tqdm(range(B), desc='Processing samples') if progress else range(B)
        
        for i in sample_iter:
            x_i = x[i:i+1]
            target_class = target_classes[i]
            
            values = self.compute_all_shapley_values(x_i, target_class, progress=False)
            
            for f, v in values.items():
                all_values[f].append(v)
        
        return {f: np.array(v) for f, v in all_values.items()}
    
    def explain_prediction(
        self,
        x: torch.Tensor,
        target_class: Optional[int] = None,
        progress: bool = True,
    ) -> Dict:
        """Generate a complete explanation for a prediction.
        
        Args:
            x: Input sequence (1, C, T, V, M).
            target_class: Target class. If None, uses predicted class.
            progress: Show progress bar.
        
        Returns:
            Dictionary containing:
                - 'target_class': The explained class
                - 'prediction_prob': Model's probability for target class
                - 'shapley_values': Dict of Shapley values
                - 'baseline_value': Value function with empty coalition
                - 'full_value': Value function with full coalition
        """
        # Get prediction
        with torch.no_grad():
            output = self.classifier(x)
            # Handle models that return (logits, aux_data) tuples (e.g., Hyper-GCN)
            logits = output[0] if isinstance(output, tuple) else output
            probs = F.softmax(logits, dim=-1)
            
            if target_class is None:
                target_class = logits.argmax(dim=-1).item()
            
            prediction_prob = probs[0, target_class].item()
        
        # Compute Shapley values
        shapley_values = self.compute_all_shapley_values(x, target_class, progress=progress)
        
        # Compute baseline and full values
        baseline_value = self.value_function(x, set(), target_class)
        full_value = self.value_function(x, set(self.feature_groups.keys()), target_class)
        
        return {
            'target_class': target_class,
            'prediction_prob': prediction_prob,
            'shapley_values': shapley_values,
            'baseline_value': baseline_value,
            'full_value': full_value,
        }


def create_default_feature_groups(
    include_spatial: bool = True,
    include_temporal: bool = True,
) -> Dict[str, Dict]:
    """Create default feature groups for skeleton data.
    
    Args:
        include_spatial: Include body part features.
        include_temporal: Include temporal segment features.
    
    Returns:
        Feature groups dictionary.
    """
    feature_groups = {}
    
    if include_spatial:
        for part in DEFAULT_SPATIAL_FEATURES:
            feature_groups[part] = {
                'type': 'spatial',
                'parts': [part],
            }
    
    if include_temporal:
        temporal_segments = [
            ('frames_0_15', list(range(0, 16))),
            ('frames_16_31', list(range(16, 32))),
            ('frames_32_47', list(range(32, 48))),
            ('frames_48_63', list(range(48, 64))),
        ]
        for name, frames in temporal_segments:
            feature_groups[name] = {
                'type': 'temporal',
                'frames': frames,
            }
    
    return feature_groups
