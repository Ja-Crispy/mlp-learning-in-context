"""Weight matrix analysis for mechanistic interpretability."""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.decomposition import PCA


class WeightAnalyzer:
    """
    Analyze weight matrices to understand in-context learning mechanisms.

    Performs:
    - SVD analysis
    - Spectrum analysis
    - Rank estimation
    - Pattern detection
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.weight_matrices = self._extract_weight_matrices()

    def _extract_weight_matrices(self) -> Dict[str, torch.Tensor]:
        """Extract all weight matrices from model."""
        weights = {}

        for name, param in self.model.named_parameters():
            if 'weight' in name and param.dim() == 2:
                weights[name] = param.detach().cpu()

        return weights

    def compute_svd(self, layer_name: Optional[str] = None) -> Dict[str, Dict]:
        """
        Compute SVD of weight matrices.

        Args:
            layer_name: Specific layer to analyze (None for all)

        Returns:
            Dictionary with SVD results (U, S, V) for each layer
        """
        results = {}

        weights_to_analyze = {layer_name: self.weight_matrices[layer_name]} if layer_name else self.weight_matrices

        for name, W in weights_to_analyze.items():
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)

            results[name] = {
                'U': U,
                'S': S,
                'Vh': Vh,
                'rank': torch.sum(S > 1e-6).item(),
                'effective_rank': self._effective_rank(S),
                'condition_number': (S[0] / S[-1]).item() if S[-1] > 1e-10 else float('inf')
            }

        return results

    def _effective_rank(self, singular_values: torch.Tensor, threshold: float = 0.99) -> int:
        """
        Compute effective rank.

        Effective rank is the number of singular values needed to capture
        `threshold` fraction of total variance.
        """
        total_variance = (singular_values ** 2).sum()
        cumulative_variance = torch.cumsum(singular_values ** 2, dim=0)
        effective_rank = torch.searchsorted(
            cumulative_variance,
            threshold * total_variance
        ).item() + 1

        return min(effective_rank, len(singular_values))

    def analyze_spectrum(self, layer_name: Optional[str] = None) -> Dict[str, np.ndarray]:
        """
        Analyze singular value spectrum.

        Args:
            layer_name: Specific layer to analyze

        Returns:
            Dictionary with spectrum statistics
        """
        svd_results = self.compute_svd(layer_name)
        spectrum_stats = {}

        for name, result in svd_results.items():
            S = result['S'].numpy()

            spectrum_stats[name] = {
                'singular_values': S,
                'normalized_sv': S / S.sum(),
                'log_sv': np.log10(S + 1e-10),
                'cumulative_variance': np.cumsum(S ** 2) / (S ** 2).sum(),
                'rank': result['rank'],
                'effective_rank': result['effective_rank'],
                'condition_number': result['condition_number']
            }

        return spectrum_stats

    def detect_low_rank_structure(self, threshold: float = 0.9) -> Dict[str, bool]:
        """
        Detect if weight matrices have low-rank structure.

        A matrix is considered low-rank if effective_rank << min(m, n).

        Args:
            threshold: Variance threshold for effective rank

        Returns:
            Dictionary indicating if each layer is low-rank
        """
        svd_results = self.compute_svd()
        low_rank_layers = {}

        for name, result in svd_results.items():
            weight = self.weight_matrices[name]
            min_dim = min(weight.shape)
            effective_rank = result['effective_rank']

            # Consider low-rank if effective rank < 50% of minimum dimension
            is_low_rank = effective_rank < 0.5 * min_dim
            low_rank_layers[name] = is_low_rank

        return low_rank_layers

    def compute_weight_norms(self) -> Dict[str, float]:
        """Compute various norms of weight matrices."""
        norms = {}

        for name, W in self.weight_matrices.items():
            norms[name] = {
                'frobenius': torch.norm(W, p='fro').item(),
                'nuclear': torch.norm(W, p='nuc').item(),
                'spectral': torch.linalg.matrix_norm(W, ord=2).item(),
                'l1': torch.norm(W, p=1).item(),
            }

        return norms

    def analyze_attention_like_patterns(self, layer_name: str) -> Dict[str, np.ndarray]:
        """
        Analyze if weight matrix exhibits attention-like patterns.

        For in-context learning, we expect certain rows/columns to act like
        attention mechanisms, selecting relevant context examples.

        Args:
            layer_name: Name of layer to analyze

        Returns:
            Dictionary with attention pattern statistics
        """
        W = self.weight_matrices[layer_name].numpy()

        # Compute row and column norms
        row_norms = np.linalg.norm(W, axis=1)
        col_norms = np.linalg.norm(W, axis=0)

        # Compute entropy of softmax-normalized rows/cols
        row_entropy = []
        for row in W:
            probs = np.exp(row) / np.exp(row).sum()
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            row_entropy.append(entropy)

        col_entropy = []
        for col in W.T:
            probs = np.exp(col) / np.exp(col).sum()
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            col_entropy.append(entropy)

        return {
            'row_norms': row_norms,
            'col_norms': col_norms,
            'row_entropy': np.array(row_entropy),
            'col_entropy': np.array(col_entropy),
            'sparsity': (np.abs(W) < 1e-3).sum() / W.size
        }


def analyze_weight_spectrum(
    model: nn.Module,
    layer_names: Optional[List[str]] = None
) -> Dict[str, Dict]:
    """
    Convenience function to analyze weight spectrum.

    Args:
        model: PyTorch model
        layer_names: Specific layers to analyze (None for all)

    Returns:
        Dictionary with spectrum analysis
    """
    analyzer = WeightAnalyzer(model)

    if layer_names is None:
        layer_names = list(analyzer.weight_matrices.keys())

    results = {}
    for layer_name in layer_names:
        if layer_name in analyzer.weight_matrices:
            results[layer_name] = analyzer.analyze_spectrum(layer_name)

    return results


def compare_weight_changes(
    model_before: nn.Module,
    model_after: nn.Module
) -> Dict[str, float]:
    """
    Compare weight matrices before and after training.

    Useful for understanding what the model learned.

    Args:
        model_before: Model before training
        model_after: Model after training

    Returns:
        Dictionary with change metrics
    """
    changes = {}

    for (name_before, param_before), (name_after, param_after) in zip(
        model_before.named_parameters(),
        model_after.named_parameters()
    ):
        if name_before != name_after:
            continue

        if param_before.dim() == 2:  # Weight matrix
            W_before = param_before.detach().cpu()
            W_after = param_after.detach().cpu()

            delta = W_after - W_before

            changes[name_before] = {
                'frobenius_norm': torch.norm(delta, p='fro').item(),
                'relative_change': (torch.norm(delta, p='fro') / torch.norm(W_before, p='fro')).item(),
                'max_change': torch.abs(delta).max().item(),
                'mean_change': torch.abs(delta).mean().item(),
            }

    return changes
