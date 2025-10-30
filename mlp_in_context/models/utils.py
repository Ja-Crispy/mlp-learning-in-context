"""Utility functions for models."""

import torch
import torch.nn as nn
from typing import Dict, Any


def count_parameters(model: nn.Module) -> int:
    """Count total number of parameters in a model."""
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    """Count number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model: nn.Module) -> Dict[str, Any]:
    """
    Get comprehensive information about a model.

    Args:
        model: PyTorch model

    Returns:
        Dictionary with model information
    """
    total_params = count_parameters(model)
    trainable_params = count_trainable_parameters(model)

    info = {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'frozen_params': total_params - trainable_params,
        'model_size_mb': total_params * 4 / (1024 ** 2),  # Assuming fp32
    }

    return info


def prepare_mlp_input(
    context_x: torch.Tensor,
    context_y: torch.Tensor,
    query_x: torch.Tensor
) -> torch.Tensor:
    """
    Prepare input for vanilla MLP by flattening context and query.

    Args:
        context_x: Context features of shape (batch, context_len, feature_dim)
        context_y: Context labels of shape (batch, context_len, label_dim)
        query_x: Query features of shape (batch, feature_dim)

    Returns:
        Flattened input of shape (batch, context_len * (feature_dim + label_dim) + feature_dim)
    """
    batch_size, context_len, feature_dim = context_x.shape
    label_dim = context_y.shape[-1]

    # Interleave x and y for each context example
    # Shape: (batch, context_len, feature_dim + label_dim)
    context_pairs = torch.cat([context_x, context_y], dim=-1)

    # Flatten context
    context_flat = context_pairs.reshape(batch_size, -1)

    # Concatenate with query (no label for query)
    return torch.cat([context_flat, query_x], dim=-1)


def optimal_linear_regression_mse(noise_std: float = 0.1) -> float:
    """
    Compute optimal (Bayes) MSE for linear regression task.

    For the task with Gaussian noise N(0, noise_std^2), the optimal MSE
    is simply the noise variance.

    Args:
        noise_std: Standard deviation of additive Gaussian noise

    Returns:
        Optimal MSE
    """
    return noise_std ** 2


def compute_squared_error_from_lsq(
    predictions: torch.Tensor,
    context_x: torch.Tensor,
    context_y: torch.Tensor,
    query_x: torch.Tensor
) -> torch.Tensor:
    """
    Compute squared error relative to least squares solution.

    This measures if the model performs in-context learning (ICL) versus
    in-weight learning (IWL).

    Args:
        predictions: Model predictions of shape (batch, 1)
        context_x: Context features of shape (batch, context_len, feature_dim)
        context_y: Context labels of shape (batch, context_len, 1)
        query_x: Query features of shape (batch, feature_dim)

    Returns:
        Squared error tensor of shape (batch,)
    """
    batch_size = context_x.shape[0]
    device = context_x.device

    # Compute least squares solution for each task
    lsq_predictions = []
    for i in range(batch_size):
        X = context_x[i]  # (context_len, feature_dim)
        y = context_y[i]  # (context_len, 1)
        x_q = query_x[i]  # (feature_dim,)

        # Solve: beta = (X^T X)^{-1} X^T y
        try:
            XtX = X.T @ X
            Xty = X.T @ y
            beta = torch.linalg.solve(XtX, Xty)  # (feature_dim, 1)
            y_pred = x_q @ beta  # (1,)
            lsq_predictions.append(y_pred)
        except:
            # If singular, use Moore-Penrose pseudoinverse
            beta = torch.linalg.lstsq(X, y).solution
            y_pred = x_q @ beta
            lsq_predictions.append(y_pred)

    lsq_predictions = torch.stack(lsq_predictions).to(device)  # (batch, 1)

    # Compute squared error
    return ((predictions - lsq_predictions) ** 2).squeeze()


def save_model(model: nn.Module, path: str, metadata: Dict[str, Any] = None):
    """
    Save model checkpoint with metadata.

    Args:
        model: PyTorch model
        path: Save path
        metadata: Optional metadata dictionary
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_info': get_model_info(model),
    }

    if metadata:
        checkpoint['metadata'] = metadata

    torch.save(checkpoint, path)


def load_model(model: nn.Module, path: str, device: str = 'cpu') -> Dict[str, Any]:
    """
    Load model checkpoint.

    Args:
        model: PyTorch model
        path: Checkpoint path
        device: Device to load to

    Returns:
        Metadata dictionary
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    return checkpoint.get('metadata', {})
