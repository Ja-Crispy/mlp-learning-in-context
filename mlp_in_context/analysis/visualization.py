"""Visualization tools for analysis."""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import seaborn as sns


def plot_weight_matrices(
    model: nn.Module,
    layer_names: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (15, 5),
    save_path: Optional[str] = None
):
    """
    Visualize weight matrices as heatmaps.

    Args:
        model: PyTorch model
        layer_names: Specific layers to plot (None for all)
        figsize: Figure size
        save_path: Path to save figure (None to display)
    """
    # Extract weight matrices
    weights = {}
    for name, param in model.named_parameters():
        if 'weight' in name and param.dim() == 2:
            if layer_names is None or name in layer_names:
                weights[name] = param.detach().cpu().numpy()

    num_layers = len(weights)
    if num_layers == 0:
        print("No weight matrices found")
        return

    fig, axes = plt.subplots(1, num_layers, figsize=figsize)
    if num_layers == 1:
        axes = [axes]

    for ax, (name, W) in zip(axes, weights.items()):
        im = ax.imshow(W, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel('Input dim')
        ax.set_ylabel('Output dim')
        plt.colorbar(im, ax=ax)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()


def plot_singular_values(
    singular_values: Dict[str, np.ndarray],
    figsize: Tuple[int, int] = (12, 5),
    save_path: Optional[str] = None
):
    """
    Plot singular value spectrum for weight matrices.

    Args:
        singular_values: Dictionary mapping layer names to singular values
        figsize: Figure size
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    for name, S in singular_values.items():
        ax1.plot(S, marker='o', markersize=3, label=name, alpha=0.7)
        ax2.plot(np.log10(S + 1e-10), marker='o', markersize=3, label=name, alpha=0.7)

    ax1.set_xlabel('Index')
    ax1.set_ylabel('Singular Value')
    ax1.set_title('Singular Value Spectrum')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_xlabel('Index')
    ax2.set_ylabel('Log10(Singular Value)')
    ax2.set_title('Singular Value Spectrum (Log Scale)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()


def plot_attention_patterns(
    attention_matrix: np.ndarray,
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[str] = None
):
    """
    Plot attention-like patterns in weight matrix.

    Args:
        attention_matrix: Matrix to visualize as attention
        figsize: Figure size
        save_path: Path to save figure
    """
    plt.figure(figsize=figsize)

    # Normalize rows to sum to 1 (like attention)
    row_sums = attention_matrix.sum(axis=1, keepdims=True)
    normalized = attention_matrix / (row_sums + 1e-10)

    sns.heatmap(normalized, cmap='viridis', cbar_kws={'label': 'Attention Weight'})
    plt.xlabel('Context Position')
    plt.ylabel('Query Position')
    plt.title('Attention-like Pattern')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()


def plot_training_curves(
    metrics: Dict[str, List[float]],
    figsize: Tuple[int, int] = (12, 5),
    save_path: Optional[str] = None
):
    """
    Plot training curves.

    Args:
        metrics: Dictionary mapping metric names to lists of values
        figsize: Figure size
        save_path: Path to save figure
    """
    num_metrics = len(metrics)
    fig, axes = plt.subplots(1, num_metrics, figsize=figsize)

    if num_metrics == 1:
        axes = [axes]

    for ax, (name, values) in zip(axes, metrics.items()):
        ax.plot(values, linewidth=2)
        ax.set_xlabel('Step')
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()


def plot_effective_rank(
    spectrum_stats: Dict[str, Dict],
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[str] = None
):
    """
    Plot cumulative variance explained (for effective rank analysis).

    Args:
        spectrum_stats: Dictionary from analyze_spectrum
        figsize: Figure size
        save_path: Path to save
    """
    plt.figure(figsize=figsize)

    for name, stats in spectrum_stats.items():
        cumulative_var = stats['cumulative_variance']
        plt.plot(cumulative_var, marker='o', markersize=3, label=name, alpha=0.7)

    plt.axhline(y=0.9, color='r', linestyle='--', label='90% variance', alpha=0.5)
    plt.axhline(y=0.99, color='orange', linestyle='--', label='99% variance', alpha=0.5)

    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Variance Explained')
    plt.title('Effective Rank Analysis')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()


def plot_loss_landscape_2d(
    model: nn.Module,
    dataloader,
    device: str = 'cpu',
    steps: int = 20,
    alpha_range: Tuple[float, float] = (-1, 1),
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[str] = None
):
    """
    Plot 2D loss landscape around current parameters.

    Args:
        model: Model
        dataloader: DataLoader for loss computation
        device: Device
        steps: Number of steps in each direction
        alpha_range: Range for perturbation
        figsize: Figure size
        save_path: Path to save
    """
    # Get two random directions
    direction1 = [torch.randn_like(p) for p in model.parameters()]
    direction2 = [torch.randn_like(p) for p in model.parameters()]

    # Normalize directions
    norm1 = torch.sqrt(sum(torch.sum(d ** 2) for d in direction1))
    norm2 = torch.sqrt(sum(torch.sum(d ** 2) for d in direction2))
    direction1 = [d / norm1 for d in direction1]
    direction2 = [d / norm2 for d in direction2]

    # Store original parameters
    original_params = [p.clone() for p in model.parameters()]

    # Create grid
    alphas = np.linspace(alpha_range[0], alpha_range[1], steps)
    betas = np.linspace(alpha_range[0], alpha_range[1], steps)
    losses = np.zeros((steps, steps))

    model.eval()
    with torch.no_grad():
        for i, alpha in enumerate(alphas):
            for j, beta in enumerate(betas):
                # Perturb parameters
                for p, orig, d1, d2 in zip(model.parameters(), original_params, direction1, direction2):
                    p.data = orig + alpha * d1 + beta * d2

                # Compute loss
                loss_sum = 0
                count = 0
                for batch_idx, batch in enumerate(dataloader):
                    if batch_idx >= 10:  # Only use 10 batches
                        break

                    context_x = batch['context_x'].to(device)
                    context_y = batch['context_y'].to(device)
                    query_x = batch['query_x'].to(device)
                    query_y = batch['query_y'].to(device)

                    if hasattr(model, 'prepare_input'):
                        model_input = model.prepare_input(context_x, context_y, query_x)
                    else:
                        from ..models.utils import prepare_mlp_input
                        model_input = prepare_mlp_input(context_x, context_y, query_x)

                    pred = model(model_input)
                    loss = nn.functional.mse_loss(pred, query_y)
                    loss_sum += loss.item()
                    count += 1

                losses[i, j] = loss_sum / max(count, 1)

    # Restore original parameters
    for p, orig in zip(model.parameters(), original_params):
        p.data = orig

    # Plot
    plt.figure(figsize=figsize)
    plt.contourf(alphas, betas, losses.T, levels=20, cmap='viridis')
    plt.colorbar(label='Loss')
    plt.xlabel('Direction 1')
    plt.ylabel('Direction 2')
    plt.title('Loss Landscape (2D slice)')
    plt.scatter([0], [0], color='red', s=100, marker='x', label='Current parameters')
    plt.legend()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
