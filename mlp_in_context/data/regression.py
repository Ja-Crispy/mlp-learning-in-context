"""In-context linear regression task generation."""

import torch
import numpy as np
from typing import Tuple, Optional, Literal
from torch.utils.data import IterableDataset


class LinearRegressionGenerator:
    """
    Generator for in-context linear regression tasks.

    Tasks are of the form: y = x^T β + ε
    where β ~ N(0, I/n), ε ~ N(0, noise_std^2)

    Args:
        input_dim: Dimension of input features
        context_len: Number of context examples
        noise_std: Standard deviation of Gaussian noise
        task_distribution: 'finite' (fixed pool) or 'unrestricted' (new each time)
        num_tasks: Number of tasks in pool (for finite distribution)
        device: Device to generate tensors on
    """

    def __init__(
        self,
        input_dim: int,
        context_len: int,
        noise_std: float = 0.1,
        task_distribution: Literal['finite', 'unrestricted'] = 'unrestricted',
        num_tasks: int = 100,
        device: str = 'cpu'
    ):
        self.input_dim = input_dim
        self.context_len = context_len
        self.noise_std = noise_std
        self.task_distribution = task_distribution
        self.num_tasks = num_tasks
        self.device = device

        # For finite distribution, pre-generate task pool
        if task_distribution == 'finite':
            self.task_pool = self._generate_task_pool()
        else:
            self.task_pool = None

    def _generate_task_pool(self) -> torch.Tensor:
        """Generate fixed pool of weight vectors."""
        # β ~ N(0, I/n)
        scale = 1.0 / np.sqrt(self.input_dim)
        return torch.randn(self.num_tasks, self.input_dim, device=self.device) * scale

    def _sample_weight_vector(self) -> torch.Tensor:
        """Sample a weight vector β."""
        if self.task_distribution == 'finite':
            # Sample from pool
            idx = np.random.randint(0, self.num_tasks)
            return self.task_pool[idx]
        else:
            # Sample new vector
            scale = 1.0 / np.sqrt(self.input_dim)
            return torch.randn(self.input_dim, device=self.device) * scale

    def generate_batch(
        self,
        batch_size: int,
        return_weights: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate a batch of in-context learning tasks.

        Args:
            batch_size: Number of tasks in batch
            return_weights: Whether to return true weight vectors

        Returns:
            context_x: Context inputs (batch, context_len, input_dim)
            context_y: Context labels (batch, context_len, 1)
            query_x: Query inputs (batch, input_dim)
            query_y: Query labels (batch, 1)
            [weights]: Optional true weights (batch, input_dim) if return_weights=True
        """
        context_x = torch.randn(batch_size, self.context_len, self.input_dim, device=self.device)
        query_x = torch.randn(batch_size, self.input_dim, device=self.device)

        context_y = []
        query_y = []
        weights = []

        for i in range(batch_size):
            # Sample weight vector for this task
            beta = self._sample_weight_vector()
            weights.append(beta)

            # Generate context labels: y = x^T β + ε
            y_ctx = context_x[i] @ beta  # (context_len,)
            noise_ctx = torch.randn(self.context_len, device=self.device) * self.noise_std
            y_ctx = y_ctx + noise_ctx
            context_y.append(y_ctx.unsqueeze(-1))

            # Generate query label
            y_q = query_x[i] @ beta  # scalar
            noise_q = torch.randn(1, device=self.device) * self.noise_std
            y_q = y_q + noise_q
            query_y.append(y_q.unsqueeze(-1))

        context_y = torch.stack(context_y)  # (batch, context_len, 1)
        query_y = torch.stack(query_y)  # (batch, 1)

        if return_weights:
            weights = torch.stack(weights)  # (batch, input_dim)
            return context_x, context_y, query_x, query_y, weights

        return context_x, context_y, query_x, query_y

    def optimal_mse(self) -> float:
        """Return optimal (Bayes) MSE for this task."""
        return self.noise_std ** 2


class LinearRegressionDataset(IterableDataset):
    """
    Iterable dataset for in-context linear regression.

    Generates infinite stream of tasks.

    Args:
        input_dim: Dimension of input features
        context_len: Number of context examples
        noise_std: Standard deviation of Gaussian noise
        task_distribution: 'finite' or 'unrestricted'
        num_tasks: Number of tasks in pool (for finite)
        device: Device to generate tensors on
    """

    def __init__(
        self,
        input_dim: int,
        context_len: int,
        noise_std: float = 0.1,
        task_distribution: Literal['finite', 'unrestricted'] = 'unrestricted',
        num_tasks: int = 100,
        device: str = 'cpu'
    ):
        super().__init__()
        self.generator = LinearRegressionGenerator(
            input_dim=input_dim,
            context_len=context_len,
            noise_std=noise_std,
            task_distribution=task_distribution,
            num_tasks=num_tasks,
            device=device
        )

    def __iter__(self):
        """Infinite iteration over tasks."""
        while True:
            context_x, context_y, query_x, query_y = self.generator.generate_batch(batch_size=1)
            yield {
                'context_x': context_x.squeeze(0),
                'context_y': context_y.squeeze(0),
                'query_x': query_x.squeeze(0),
                'query_y': query_y.squeeze(0)
            }


class CurriculumLinearRegressionGenerator:
    """
    Curriculum learning for linear regression.

    Gradually increases task difficulty by varying:
    - Context length
    - Input dimension
    - Noise level

    Args:
        min_context_len: Minimum context length
        max_context_len: Maximum context length
        min_input_dim: Minimum input dimension
        max_input_dim: Maximum input dimension
        min_noise_std: Minimum noise std
        max_noise_std: Maximum noise std
        curriculum_steps: Number of steps to go from min to max
        device: Device
    """

    def __init__(
        self,
        min_context_len: int = 2,
        max_context_len: int = 32,
        min_input_dim: int = 4,
        max_input_dim: int = 16,
        min_noise_std: float = 0.05,
        max_noise_std: float = 0.2,
        curriculum_steps: int = 10,
        device: str = 'cpu'
    ):
        self.min_context_len = min_context_len
        self.max_context_len = max_context_len
        self.min_input_dim = min_input_dim
        self.max_input_dim = max_input_dim
        self.min_noise_std = min_noise_std
        self.max_noise_std = max_noise_std
        self.curriculum_steps = curriculum_steps
        self.device = device
        self.current_step = 0

    def get_current_params(self) -> dict:
        """Get current curriculum parameters."""
        progress = min(self.current_step / self.curriculum_steps, 1.0)

        context_len = int(self.min_context_len + progress * (self.max_context_len - self.min_context_len))
        input_dim = int(self.min_input_dim + progress * (self.max_input_dim - self.min_input_dim))
        noise_std = self.min_noise_std + progress * (self.max_noise_std - self.min_noise_std)

        return {
            'context_len': context_len,
            'input_dim': input_dim,
            'noise_std': noise_std
        }

    def step(self):
        """Advance curriculum by one step."""
        self.current_step += 1

    def create_generator(self, **kwargs) -> LinearRegressionGenerator:
        """Create generator with current curriculum parameters."""
        params = self.get_current_params()
        params.update(kwargs)
        params['device'] = self.device
        return LinearRegressionGenerator(**params)
