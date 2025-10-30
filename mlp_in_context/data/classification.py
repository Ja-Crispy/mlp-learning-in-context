"""In-context classification task generation."""

import torch
import numpy as np
from typing import Tuple, Literal
from torch.utils.data import IterableDataset


class ClassificationGenerator:
    """
    Generator for in-context classification tasks.

    Generates tasks with linear or XOR-style decision boundaries.

    Args:
        input_dim: Dimension of input features
        num_classes: Number of classes
        context_len: Number of context examples
        boundary_type: 'linear' or 'xor'
        device: Device to generate tensors on
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        context_len: int,
        boundary_type: Literal['linear', 'xor'] = 'linear',
        device: str = 'cpu'
    ):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.context_len = context_len
        self.boundary_type = boundary_type
        self.device = device

    def _sample_linear_classifier(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample a linear classifier.

        Returns:
            weight: Weight matrix (input_dim, num_classes)
            bias: Bias vector (num_classes,)
        """
        scale = 1.0 / np.sqrt(self.input_dim)
        weight = torch.randn(self.input_dim, self.num_classes, device=self.device) * scale
        bias = torch.randn(self.num_classes, device=self.device) * 0.1
        return weight, bias

    def _classify_linear(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """Apply linear classifier."""
        logits = x @ weight + bias
        return torch.argmax(logits, dim=-1)

    def _sample_xor_classifier(self) -> dict:
        """
        Sample an XOR-style classifier.

        Uses two hyperplanes to create XOR-like decision boundary.

        Returns:
            Dictionary with classifier parameters
        """
        # Sample two random hyperplanes
        scale = 1.0 / np.sqrt(self.input_dim)
        w1 = torch.randn(self.input_dim, device=self.device) * scale
        w2 = torch.randn(self.input_dim, device=self.device) * scale
        b1 = torch.randn(1, device=self.device) * 0.1
        b2 = torch.randn(1, device=self.device) * 0.1

        return {'w1': w1, 'w2': w2, 'b1': b1, 'b2': b2}

    def _classify_xor(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        """Apply XOR classifier."""
        # Compute signs of two hyperplanes
        sign1 = ((x @ params['w1'] + params['b1']) > 0).long()
        sign2 = ((x @ params['w2'] + params['b2']) > 0).long()

        # XOR of signs (maps to num_classes)
        labels = (sign1 + 2 * sign2) % self.num_classes
        return labels

    def generate_batch(
        self,
        batch_size: int,
        balanced: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate a batch of classification tasks.

        Args:
            batch_size: Number of tasks in batch
            balanced: Whether to balance classes in context

        Returns:
            context_x: Context inputs (batch, context_len, input_dim)
            context_y: Context labels (batch, context_len) as class indices
            query_x: Query inputs (batch, input_dim)
            query_y: Query labels (batch,) as class indices
        """
        context_x_list = []
        context_y_list = []
        query_x_list = []
        query_y_list = []

        for _ in range(batch_size):
            # Sample classifier
            if self.boundary_type == 'linear':
                weight, bias = self._sample_linear_classifier()
                classifier = lambda x: self._classify_linear(x, weight, bias)
            else:  # xor
                params = self._sample_xor_classifier()
                classifier = lambda x: self._classify_xor(x, params)

            # Generate context examples
            if balanced:
                # Ensure balanced classes in context
                examples_per_class = max(1, self.context_len // self.num_classes)
                context_x = []
                context_y = []

                for c in range(self.num_classes):
                    # Sample points until we get enough of this class
                    class_examples = []
                    while len(class_examples) < examples_per_class:
                        x = torch.randn(self.input_dim, device=self.device)
                        y = classifier(x.unsqueeze(0)).item()
                        if y == c:
                            class_examples.append(x)

                    context_x.extend(class_examples[:examples_per_class])
                    context_y.extend([c] * examples_per_class)

                # Trim or pad to exact context_len
                context_x = context_x[:self.context_len]
                context_y = context_y[:self.context_len]

                # Shuffle
                perm = torch.randperm(len(context_x))
                context_x = torch.stack(context_x)[perm]
                context_y = torch.tensor(context_y, device=self.device)[perm]

            else:
                # Random sampling
                context_x = torch.randn(self.context_len, self.input_dim, device=self.device)
                context_y = classifier(context_x)

            # Generate query
            query_x = torch.randn(self.input_dim, device=self.device)
            query_y = classifier(query_x.unsqueeze(0)).squeeze(0)

            context_x_list.append(context_x)
            context_y_list.append(context_y)
            query_x_list.append(query_x)
            query_y_list.append(query_y)

        context_x = torch.stack(context_x_list)
        context_y = torch.stack(context_y_list)
        query_x = torch.stack(query_x_list)
        query_y = torch.stack(query_y_list)

        return context_x, context_y, query_x, query_y


class ClassificationDataset(IterableDataset):
    """
    Iterable dataset for in-context classification.

    Args:
        input_dim: Dimension of input features
        num_classes: Number of classes
        context_len: Number of context examples
        boundary_type: 'linear' or 'xor'
        balanced: Whether to balance classes in context
        device: Device to generate tensors on
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        context_len: int,
        boundary_type: Literal['linear', 'xor'] = 'linear',
        balanced: bool = True,
        device: str = 'cpu'
    ):
        super().__init__()
        self.generator = ClassificationGenerator(
            input_dim=input_dim,
            num_classes=num_classes,
            context_len=context_len,
            boundary_type=boundary_type,
            device=device
        )
        self.balanced = balanced

    def __iter__(self):
        """Infinite iteration over tasks."""
        while True:
            context_x, context_y, query_x, query_y = self.generator.generate_batch(
                batch_size=1,
                balanced=self.balanced
            )
            yield {
                'context_x': context_x.squeeze(0),
                'context_y': context_y.squeeze(0),
                'query_x': query_x.squeeze(0),
                'query_y': query_y.squeeze(0)
            }
