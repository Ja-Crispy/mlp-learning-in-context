"""MLP-Mixer implementation for in-context learning."""

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange


class MLPBlock(nn.Module):
    """MLP block with GELU activation and dropout."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MixerBlock(nn.Module):
    """Mixer block with token-mixing and channel-mixing MLPs."""

    def __init__(
        self,
        num_tokens: int,
        num_channels: int,
        token_expansion: int = 4,
        channel_expansion: int = 4,
        dropout: float = 0.0
    ):
        super().__init__()

        # Token-mixing MLP (operates on token dimension)
        self.token_mixing = nn.Sequential(
            nn.LayerNorm(num_channels),
            Rearrange('b n c -> b c n'),
            MLPBlock(num_tokens, num_tokens * token_expansion, dropout),
            Rearrange('b c n -> b n c')
        )

        # Channel-mixing MLP (operates on channel dimension)
        self.channel_mixing = nn.Sequential(
            nn.LayerNorm(num_channels),
            MLPBlock(num_channels, num_channels * channel_expansion, dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input of shape (batch_size, num_tokens, num_channels)

        Returns:
            Output of shape (batch_size, num_tokens, num_channels)
        """
        x = x + self.token_mixing(x)
        x = x + self.channel_mixing(x)
        return x


class MLPMixer(nn.Module):
    """
    MLP-Mixer for in-context learning.

    Treats each (x, y) pair as a token and applies mixer blocks.

    Args:
        feature_dim: Dimension of input features x
        label_dim: Dimension of labels y (1 for regression)
        num_blocks: Number of mixer blocks
        hidden_dim: Hidden dimension for channels
        token_expansion: Expansion factor for token-mixing MLP
        channel_expansion: Expansion factor for channel-mixing MLP
        max_context_len: Maximum context length
        dropout: Dropout probability
    """

    def __init__(
        self,
        feature_dim: int,
        label_dim: int = 1,
        num_blocks: int = 4,
        hidden_dim: int = 128,
        token_expansion: int = 2,
        channel_expansion: int = 4,
        max_context_len: int = 32,
        dropout: float = 0.0
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.label_dim = label_dim
        self.num_blocks = num_blocks
        self.hidden_dim = hidden_dim
        self.max_context_len = max_context_len

        # Token dimension: context + query
        num_tokens = max_context_len + 1

        # Patch embedding: project (x, y) pairs to hidden_dim
        patch_dim = feature_dim + label_dim
        self.patch_embedding = nn.Linear(patch_dim, hidden_dim)

        # Mixer blocks
        self.mixer_blocks = nn.ModuleList([
            MixerBlock(
                num_tokens=num_tokens,
                num_channels=hidden_dim,
                token_expansion=token_expansion,
                channel_expansion=channel_expansion,
                dropout=dropout
            )
            for _ in range(num_blocks)
        ])

        # Layer norm
        self.norm = nn.LayerNorm(hidden_dim)

        # Output head: extract query token and predict
        self.output_head = nn.Linear(hidden_dim, label_dim)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, num_tokens, patch_dim)
               where num_tokens = context_len + 1 (context + query)
               and patch_dim = feature_dim + label_dim
               The last token should have label=0 (placeholder for query)

        Returns:
            Output tensor of shape (batch_size, label_dim)
        """
        batch_size, num_tokens, _ = x.shape

        # Embed patches
        x = self.patch_embedding(x)  # (batch, num_tokens, hidden_dim)

        # Apply mixer blocks
        for block in self.mixer_blocks:
            x = block(x)

        x = self.norm(x)

        # Extract query token (last token) and predict
        query_token = x[:, -1, :]  # (batch, hidden_dim)
        output = self.output_head(query_token)  # (batch, label_dim)

        return output

    def get_num_params(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def prepare_input(
        context_x: torch.Tensor,
        context_y: torch.Tensor,
        query_x: torch.Tensor
    ) -> torch.Tensor:
        """
        Prepare input in the format expected by MLPMixer.

        Args:
            context_x: Context features of shape (batch, context_len, feature_dim)
            context_y: Context labels of shape (batch, context_len, label_dim)
            query_x: Query features of shape (batch, feature_dim)

        Returns:
            Input tensor of shape (batch, context_len + 1, feature_dim + label_dim)
        """
        batch_size, context_len, feature_dim = context_x.shape
        label_dim = context_y.shape[-1]

        # Concatenate context pairs
        context_pairs = torch.cat([context_x, context_y], dim=-1)

        # Create query token with placeholder label
        query_x = query_x.unsqueeze(1)  # (batch, 1, feature_dim)
        query_y = torch.zeros(batch_size, 1, label_dim, device=query_x.device)
        query_pair = torch.cat([query_x, query_y], dim=-1)

        # Concatenate context and query
        return torch.cat([context_pairs, query_pair], dim=1)
