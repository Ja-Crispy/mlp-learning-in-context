"""Probing hidden representations for in-context learning analysis."""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


class ContextProber:
    """
    Probe hidden representations to understand in-context learning.

    Analyzes:
    - Similarity to least squares solution
    - Task vector extraction
    - Context compression
    """

    def __init__(self, model: nn.Module, device: str = 'cpu'):
        self.model = model
        self.device = device
        self.activations = {}
        self.hooks = []

    def register_hooks(self, layer_names: List[str]):
        """Register forward hooks to capture activations."""
        self.activations = {name: [] for name in layer_names}

        def get_activation(name):
            def hook(model, input, output):
                self.activations[name].append(output.detach().cpu())
            return hook

        # Register hooks
        for name, module in self.model.named_modules():
            if name in layer_names:
                hook = module.register_forward_hook(get_activation(name))
                self.hooks.append(hook)

    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def clear_activations(self):
        """Clear stored activations."""
        for name in self.activations:
            self.activations[name] = []

    @torch.no_grad()
    def extract_activations(
        self,
        dataloader,
        num_batches: int = 100
    ) -> Dict[str, torch.Tensor]:
        """
        Extract activations from model.

        Args:
            dataloader: DataLoader
            num_batches: Number of batches to process

        Returns:
            Dictionary of concatenated activations
        """
        self.clear_activations()
        self.model.eval()

        for i, batch in enumerate(dataloader):
            if i >= num_batches:
                break

            context_x = batch['context_x'].to(self.device)
            context_y = batch['context_y'].to(self.device)
            query_x = batch['query_x'].to(self.device)

            # Prepare input
            if hasattr(self.model, 'prepare_input'):
                model_input = self.model.prepare_input(context_x, context_y, query_x)
            else:
                from ..models.utils import prepare_mlp_input
                model_input = prepare_mlp_input(context_x, context_y, query_x)

            # Forward pass (hooks will capture activations)
            _ = self.model(model_input)

        # Concatenate activations
        concatenated = {}
        for name, acts in self.activations.items():
            if acts:
                concatenated[name] = torch.cat(acts, dim=0)

        return concatenated

    def probe_lsq_similarity(
        self,
        dataloader,
        layer_name: str,
        num_batches: int = 100
    ) -> Dict[str, float]:
        """
        Probe hidden representations for similarity to LSQ solution.

        Measures if hidden representations encode the least-squares solution
        for the in-context task.

        Args:
            dataloader: DataLoader
            layer_name: Name of layer to probe
            num_batches: Number of batches

        Returns:
            Dictionary with similarity metrics
        """
        self.model.eval()
        hidden_reps = []
        lsq_solutions = []

        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= num_batches:
                    break

                context_x = batch['context_x'].to(self.device)
                context_y = batch['context_y'].to(self.device)
                query_x = batch['query_x'].to(self.device)

                batch_size = context_x.shape[0]

                # Compute LSQ solution for each task
                for j in range(batch_size):
                    X = context_x[j].cpu().numpy()
                    y = context_y[j].cpu().numpy()

                    # Solve: beta = (X^T X)^{-1} X^T y
                    try:
                        beta = np.linalg.lstsq(X, y, rcond=None)[0]
                    except:
                        beta = np.zeros((X.shape[1], y.shape[1]))

                    lsq_solutions.append(beta.flatten())

                # Get hidden representations (this is simplified)
                if hasattr(self.model, 'prepare_input'):
                    model_input = self.model.prepare_input(context_x, context_y, query_x)
                else:
                    from ..models.utils import prepare_mlp_input
                    model_input = prepare_mlp_input(context_x, context_y, query_x)

                # Extract activations (simplified - would need hooks for specific layer)
                output = self.model(model_input)
                hidden_reps.extend(output.cpu().numpy())

        # Convert to arrays
        hidden_reps = np.array(hidden_reps)
        lsq_solutions = np.array(lsq_solutions)

        # Train linear probe
        probe = Ridge(alpha=0.01)
        probe.fit(hidden_reps, lsq_solutions)

        predictions = probe.predict(hidden_reps)
        r2 = r2_score(lsq_solutions, predictions)

        return {
            'r2_score': r2,
            'probe_coef_norm': np.linalg.norm(probe.coef_),
        }

    def extract_task_vectors(
        self,
        dataloader,
        layer_name: str,
        num_tasks: int = 100
    ) -> torch.Tensor:
        """
        Extract task vectors from hidden representations.

        Task vectors are the mean hidden representation for each task.

        Args:
            dataloader: DataLoader with tasks
            layer_name: Layer to extract from
            num_tasks: Number of tasks

        Returns:
            Task vectors of shape (num_tasks, hidden_dim)
        """
        self.register_hooks([layer_name])
        task_vectors = []

        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= num_tasks:
                    break

                context_x = batch['context_x'].to(self.device)
                context_y = batch['context_y'].to(self.device)
                query_x = batch['query_x'].to(self.device)

                if hasattr(self.model, 'prepare_input'):
                    model_input = self.model.prepare_input(context_x, context_y, query_x)
                else:
                    from ..models.utils import prepare_mlp_input
                    model_input = prepare_mlp_input(context_x, context_y, query_x)

                _ = self.model(model_input)

                # Get activation for this batch
                if self.activations[layer_name]:
                    act = self.activations[layer_name][-1]
                    task_vectors.append(act.mean(dim=0))

        self.remove_hooks()

        if task_vectors:
            return torch.stack(task_vectors)
        else:
            return torch.tensor([])


def probe_hidden_representations(
    model: nn.Module,
    dataloader,
    layer_names: List[str],
    device: str = 'cpu',
    num_batches: int = 100
) -> Dict[str, Dict]:
    """
    Convenience function to probe hidden representations.

    Args:
        model: Model to probe
        dataloader: DataLoader
        layer_names: Layers to probe
        device: Device
        num_batches: Number of batches

    Returns:
        Dictionary with probing results
    """
    prober = ContextProber(model, device)
    results = {}

    for layer_name in layer_names:
        try:
            results[layer_name] = prober.probe_lsq_similarity(
                dataloader,
                layer_name,
                num_batches
            )
        except Exception as e:
            results[layer_name] = {'error': str(e)}

    return results
