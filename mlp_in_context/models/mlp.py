"""Vanilla MLP implementation for in-context learning."""

import torch
import torch.nn as nn
from typing import List, Optional


class VanillaMLP(nn.Module):
    """
    Vanilla MLP for in-context learning.

    Takes flattened sequence of (x, y) pairs + query x as input.
    Outputs predicted y for the query.

    Args:
        input_dim: Dimension of input features (flattened context + query)
        hidden_dims: List of hidden layer dimensions
        output_dim: Dimension of output prediction
        activation: Activation function (default: ReLU)
        dropout: Dropout probability (default: 0.0)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        activation: nn.Module = nn.ReLU(),
        dropout: float = 0.0
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim

        # Build layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(activation)
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier uniform initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, input_dim)
               where input_dim = context_len * (feature_dim + 1) + feature_dim

        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        return self.network(x)

    def get_num_params(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())

    def count_flops(self, input_dim: int) -> int:
        """
        Count FLOPs for a forward pass.

        Args:
            input_dim: Input dimension

        Returns:
            Approximate number of FLOPs
        """
        flops = 0
        prev_dim = input_dim

        for hidden_dim in self.hidden_dims:
            # Linear layer: 2 * in_features * out_features
            flops += 2 * prev_dim * hidden_dim
            # Activation: roughly 1 FLOP per neuron
            flops += hidden_dim
            prev_dim = hidden_dim

        # Output layer
        flops += 2 * prev_dim * self.output_dim

        return flops


class ResidualMLP(nn.Module):
    """
    MLP with residual connections for deeper networks.

    Args:
        input_dim: Dimension of input features
        hidden_dim: Hidden layer dimension (same for all layers)
        num_layers: Number of hidden layers
        output_dim: Dimension of output prediction
        activation: Activation function
        dropout: Dropout probability
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        output_dim: int,
        activation: nn.Module = nn.ReLU(),
        dropout: float = 0.0
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim

        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Residual blocks
        self.blocks = nn.ModuleList([
            self._make_block(hidden_dim, activation, dropout)
            for _ in range(num_layers)
        ])

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, output_dim)

        self._init_weights()

    def _make_block(self, hidden_dim: int, activation: nn.Module, dropout: float):
        """Create a residual block."""
        return nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            activation,
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connections."""
        x = self.input_proj(x)

        for block in self.blocks:
            x = x + block(x)  # Residual connection

        return self.output_proj(x)

    def get_num_params(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())
