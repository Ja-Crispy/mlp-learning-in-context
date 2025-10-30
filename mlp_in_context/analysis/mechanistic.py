"""Mechanistic analysis for in-context learning."""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional


def detect_icl_vs_iwl(
    model: nn.Module,
    dataloader,
    device: str = 'cpu',
    num_batches: int = 100,
    noise_std: float = 0.1
) -> Dict[str, float]:
    """
    Detect if model uses in-context learning (ICL) vs in-weight learning (IWL).

    ICL: Model adapts predictions based on context
    IWL: Model memorizes task distribution in weights

    Strategy:
    1. Compare performance on seen vs unseen tasks
    2. Measure prediction deviation from LSQ solution
    3. Test context sensitivity

    Args:
        model: Trained model
        dataloader: DataLoader with tasks
        device: Device
        num_batches: Number of batches to evaluate
        noise_std: Noise level for task distribution

    Returns:
        Dictionary with ICL/IWL metrics
    """
    model.eval()

    lsq_errors = []
    prediction_errors = []
    context_sensitivities = []

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_batches:
                break

            context_x = batch['context_x'].to(device)
            context_y = batch['context_y'].to(device)
            query_x = batch['query_x'].to(device)
            query_y = batch['query_y'].to(device)

            batch_size = context_x.shape[0]

            # Get model predictions
            if hasattr(model, 'prepare_input'):
                model_input = model.prepare_input(context_x, context_y, query_x)
            else:
                from ..models.utils import prepare_mlp_input
                model_input = prepare_mlp_input(context_x, context_y, query_x)

            predictions = model(model_input)

            # Compute LSQ solution for each task
            for j in range(batch_size):
                X = context_x[j].cpu().numpy()
                y = context_y[j].cpu().numpy()
                x_q = query_x[j].cpu().numpy()

                try:
                    # Least squares solution
                    beta_lsq = np.linalg.lstsq(X, y, rcond=None)[0]
                    y_lsq = x_q @ beta_lsq

                    # Compare model prediction to LSQ
                    lsq_error = np.abs(predictions[j].cpu().numpy() - y_lsq)
                    lsq_errors.append(lsq_error)

                    # Compare to true label
                    pred_error = np.abs(predictions[j].cpu().numpy() - query_y[j].cpu().numpy())
                    prediction_errors.append(pred_error)

                except:
                    pass

            # Test context sensitivity: shuffle context and measure change
            # Shuffle context examples
            perm = torch.randperm(context_x.shape[1])
            context_x_shuffled = context_x[:, perm, :]
            context_y_shuffled = context_y[:, perm, :]

            if hasattr(model, 'prepare_input'):
                model_input_shuffled = model.prepare_input(context_x_shuffled, context_y_shuffled, query_x)
            else:
                from ..models.utils import prepare_mlp_input
                model_input_shuffled = prepare_mlp_input(context_x_shuffled, context_y_shuffled, query_x)

            predictions_shuffled = model(model_input_shuffled)

            # Measure sensitivity
            sensitivity = torch.abs(predictions - predictions_shuffled).mean().item()
            context_sensitivities.append(sensitivity)

    lsq_errors = np.array(lsq_errors)
    prediction_errors = np.array(prediction_errors)
    context_sensitivities = np.array(context_sensitivities)

    # Metrics
    # ICL: Low LSQ error, high context sensitivity
    # IWL: High LSQ error, low context sensitivity

    return {
        'mean_lsq_error': float(np.mean(lsq_errors)),
        'mean_prediction_error': float(np.mean(prediction_errors)),
        'mean_context_sensitivity': float(np.mean(context_sensitivities)),
        'lsq_error_std': float(np.std(lsq_errors)),
        'icl_score': float(1.0 / (1.0 + np.mean(lsq_errors))),  # High if model matches LSQ
        'context_sensitivity_score': float(np.mean(context_sensitivities)),
    }


def analyze_gradient_flow(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    device: str = 'cpu'
) -> Dict[str, np.ndarray]:
    """
    Analyze gradient flow through the network.

    Helps understand which parts of the network are learning.

    Args:
        model: Model
        batch: Single batch
        device: Device

    Returns:
        Dictionary with gradient statistics per layer
    """
    model.train()
    model.zero_grad()

    context_x = batch['context_x'].to(device)
    context_y = batch['context_y'].to(device)
    query_x = batch['query_x'].to(device)
    query_y = batch['query_y'].to(device)

    # Forward pass
    if hasattr(model, 'prepare_input'):
        model_input = model.prepare_input(context_x, context_y, query_x)
    else:
        from ..models.utils import prepare_mlp_input
        model_input = prepare_mlp_input(context_x, context_y, query_x)

    predictions = model(model_input)
    loss = nn.functional.mse_loss(predictions, query_y)

    # Backward pass
    loss.backward()

    # Collect gradient statistics
    gradient_stats = {}

    for name, param in model.named_parameters():
        if param.grad is not None:
            grad = param.grad.detach().cpu().numpy()

            gradient_stats[name] = {
                'mean': np.mean(np.abs(grad)),
                'std': np.std(grad),
                'max': np.max(np.abs(grad)),
                'norm': np.linalg.norm(grad),
            }

    return gradient_stats


def compute_context_compression(
    model: nn.Module,
    dataloader,
    layer_name: str,
    device: str = 'cpu',
    num_batches: int = 50
) -> float:
    """
    Measure context compression in hidden representations.

    If model compresses context well, hidden representation dimension
    should be much smaller than input dimension.

    Args:
        model: Model
        dataloader: DataLoader
        layer_name: Layer to analyze
        device: Device
        num_batches: Number of batches

    Returns:
        Compression ratio
    """
    from sklearn.decomposition import PCA

    # Extract hidden representations
    activations = []
    hooks = []

    def get_activation(name):
        def hook(model, input, output):
            activations.append(output.detach().cpu().numpy())
        return hook

    # Register hook
    for name, module in model.named_modules():
        if name == layer_name:
            hook = module.register_forward_hook(get_activation(name))
            hooks.append(hook)

    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_batches:
                break

            context_x = batch['context_x'].to(device)
            context_y = batch['context_y'].to(device)
            query_x = batch['query_x'].to(device)

            if hasattr(model, 'prepare_input'):
                model_input = model.prepare_input(context_x, context_y, query_x)
            else:
                from ..models.utils import prepare_mlp_input
                model_input = prepare_mlp_input(context_x, context_y, query_x)

            _ = model(model_input)

    # Remove hooks
    for hook in hooks:
        hook.remove()

    if not activations:
        return 1.0

    # Concatenate activations
    activations = np.concatenate(activations, axis=0)

    # Flatten if needed
    if activations.ndim > 2:
        activations = activations.reshape(activations.shape[0], -1)

    # Apply PCA
    pca = PCA(n_components=min(activations.shape))
    pca.fit(activations)

    # Find effective dimensionality (95% variance)
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    effective_dim = np.searchsorted(cumsum, 0.95) + 1

    # Compression ratio
    compression_ratio = effective_dim / activations.shape[1]

    return compression_ratio
