"""Algorithmic task generation for novel extensions."""

import torch
import numpy as np
from typing import Tuple, Literal
from torch.utils.data import IterableDataset


class AlgorithmicGenerator:
    """
    Generator for algorithmic reasoning tasks.

    Supports:
    - Modular arithmetic
    - Parity computation
    - Simple function composition

    Args:
        task_type: Type of algorithmic task
        input_dim: Input dimension (for vector tasks)
        modulus: Modulus for modular arithmetic
        context_len: Number of context examples
        device: Device
    """

    def __init__(
        self,
        task_type: Literal['modular_add', 'parity', 'composition'] = 'modular_add',
        input_dim: int = 8,
        modulus: int = 10,
        context_len: int = 8,
        device: str = 'cpu'
    ):
        self.task_type = task_type
        self.input_dim = input_dim
        self.modulus = modulus
        self.context_len = context_len
        self.device = device

    def _generate_modular_add_batch(self, batch_size: int) -> Tuple:
        """
        Generate modular addition tasks: (a + b) mod m

        Input: [a, b] as one-hot vectors
        Output: (a + b) mod m as scalar
        """
        context_x_list = []
        context_y_list = []
        query_x_list = []
        query_y_list = []

        for _ in range(batch_size):
            # Generate context examples
            a_ctx = torch.randint(0, self.modulus, (self.context_len,), device=self.device)
            b_ctx = torch.randint(0, self.modulus, (self.context_len,), device=self.device)
            y_ctx = (a_ctx + b_ctx) % self.modulus

            # One-hot encode inputs
            a_onehot = torch.nn.functional.one_hot(a_ctx, num_classes=self.modulus).float()
            b_onehot = torch.nn.functional.one_hot(b_ctx, num_classes=self.modulus).float()
            context_x = torch.cat([a_onehot, b_onehot], dim=-1)  # (context_len, 2*modulus)

            # Query
            a_q = torch.randint(0, self.modulus, (1,), device=self.device)
            b_q = torch.randint(0, self.modulus, (1,), device=self.device)
            y_q = (a_q + b_q) % self.modulus

            a_q_onehot = torch.nn.functional.one_hot(a_q, num_classes=self.modulus).float()
            b_q_onehot = torch.nn.functional.one_hot(b_q, num_classes=self.modulus).float()
            query_x = torch.cat([a_q_onehot, b_q_onehot], dim=-1).squeeze(0)

            context_x_list.append(context_x)
            context_y_list.append(y_ctx.unsqueeze(-1).float())
            query_x_list.append(query_x)
            query_y_list.append(y_q.float())

        context_x = torch.stack(context_x_list)
        context_y = torch.stack(context_y_list)
        query_x = torch.stack(query_x_list)
        query_y = torch.stack(query_y_list)

        return context_x, context_y, query_x, query_y

    def _generate_parity_batch(self, batch_size: int) -> Tuple:
        """
        Generate parity computation tasks.

        Input: Binary vector
        Output: Parity (0 or 1)
        """
        context_x_list = []
        context_y_list = []
        query_x_list = []
        query_y_list = []

        for _ in range(batch_size):
            # Generate context
            context_x = torch.randint(0, 2, (self.context_len, self.input_dim),
                                     device=self.device).float()
            context_y = (context_x.sum(dim=-1) % 2).unsqueeze(-1)

            # Generate query
            query_x = torch.randint(0, 2, (self.input_dim,), device=self.device).float()
            query_y = (query_x.sum() % 2).unsqueeze(0)

            context_x_list.append(context_x)
            context_y_list.append(context_y)
            query_x_list.append(query_x)
            query_y_list.append(query_y)

        context_x = torch.stack(context_x_list)
        context_y = torch.stack(context_y_list)
        query_x = torch.stack(query_x_list)
        query_y = torch.stack(query_y_list)

        return context_x, context_y, query_x, query_y

    def _generate_composition_batch(self, batch_size: int) -> Tuple:
        """
        Generate function composition tasks: f(g(x))

        Each task defines f and g as simple linear transformations,
        and the model must learn to compose them in-context.
        """
        context_x_list = []
        context_y_list = []
        query_x_list = []
        query_y_list = []

        for _ in range(batch_size):
            # Sample f and g as scalar multipliers
            f_weight = torch.randn(1, device=self.device)
            g_weight = torch.randn(1, device=self.device)

            # Generate context
            context_x = torch.randn(self.context_len, self.input_dim, device=self.device)
            # Apply composition: f(g(x))
            g_output = context_x * g_weight
            context_y = (g_output.mean(dim=-1, keepdim=True) * f_weight)

            # Generate query
            query_x = torch.randn(self.input_dim, device=self.device)
            g_output_q = query_x * g_weight
            query_y = (g_output_q.mean() * f_weight).unsqueeze(0)

            context_x_list.append(context_x)
            context_y_list.append(context_y)
            query_x_list.append(query_x)
            query_y_list.append(query_y)

        context_x = torch.stack(context_x_list)
        context_y = torch.stack(context_y_list)
        query_x = torch.stack(query_x_list)
        query_y = torch.stack(query_y_list)

        return context_x, context_y, query_x, query_y

    def generate_batch(self, batch_size: int) -> Tuple:
        """Generate batch based on task type."""
        if self.task_type == 'modular_add':
            return self._generate_modular_add_batch(batch_size)
        elif self.task_type == 'parity':
            return self._generate_parity_batch(batch_size)
        elif self.task_type == 'composition':
            return self._generate_composition_batch(batch_size)
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")


class AlgorithmicDataset(IterableDataset):
    """
    Iterable dataset for algorithmic tasks.

    Args:
        task_type: Type of algorithmic task
        input_dim: Input dimension
        modulus: Modulus for modular arithmetic
        context_len: Number of context examples
        device: Device
    """

    def __init__(
        self,
        task_type: Literal['modular_add', 'parity', 'composition'] = 'modular_add',
        input_dim: int = 8,
        modulus: int = 10,
        context_len: int = 8,
        device: str = 'cpu'
    ):
        super().__init__()
        self.generator = AlgorithmicGenerator(
            task_type=task_type,
            input_dim=input_dim,
            modulus=modulus,
            context_len=context_len,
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
