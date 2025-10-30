"""Small Transformer baseline for in-context learning."""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        """
        return x + self.pe[:, :x.size(1), :]


class SmallTransformer(nn.Module):
    """
    Small Transformer for in-context learning baseline.

    Args:
        feature_dim: Dimension of input features
        label_dim: Dimension of labels (1 for regression)
        hidden_dim: Hidden dimension (d_model)
        num_heads: Number of attention heads
        num_layers: Number of transformer layers
        max_context_len: Maximum context length
        dropout: Dropout probability
        ff_expansion: Feedforward expansion factor
    """

    def __init__(
        self,
        feature_dim: int,
        label_dim: int = 1,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        max_context_len: int = 32,
        dropout: float = 0.1,
        ff_expansion: int = 4
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.label_dim = label_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_context_len = max_context_len

        # Input embedding: project (x, y) pairs to hidden_dim
        patch_dim = feature_dim + label_dim
        self.input_embedding = nn.Linear(patch_dim, hidden_dim)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(hidden_dim, max_len=max_context_len + 1)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * ff_expansion,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Output head
        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, label_dim)
        )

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

    def forward(self, x: torch.Tensor, src_key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, num_tokens, patch_dim)
               where num_tokens = context_len + 1 (context + query)
               and patch_dim = feature_dim + label_dim
            src_key_padding_mask: Optional mask of shape (batch_size, num_tokens)
                                  where True indicates padding

        Returns:
            Output tensor of shape (batch_size, label_dim)
        """
        # Embed input
        x = self.input_embedding(x)  # (batch, num_tokens, hidden_dim)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Apply transformer
        x = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)

        # Extract query token (last token) and predict
        query_token = x[:, -1, :]  # (batch, hidden_dim)
        output = self.output_head(query_token)

        return output

    def get_num_params(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())

    def count_flops(self, seq_len: int) -> int:
        """
        Estimate FLOPs for a forward pass.

        Args:
            seq_len: Sequence length

        Returns:
            Approximate number of FLOPs
        """
        flops = 0

        # Input embedding
        patch_dim = self.feature_dim + self.label_dim
        flops += 2 * seq_len * patch_dim * self.hidden_dim

        # Transformer layers
        for _ in range(self.num_layers):
            # Self-attention: Q, K, V projections
            flops += 3 * 2 * seq_len * self.hidden_dim * self.hidden_dim
            # Attention computation
            flops += 2 * seq_len * seq_len * self.hidden_dim
            # Output projection
            flops += 2 * seq_len * self.hidden_dim * self.hidden_dim
            # FFN
            ff_dim = self.hidden_dim * 4
            flops += 2 * seq_len * self.hidden_dim * ff_dim
            flops += 2 * seq_len * ff_dim * self.hidden_dim

        # Output head
        flops += 2 * self.hidden_dim * self.label_dim

        return flops

    @staticmethod
    def prepare_input(
        context_x: torch.Tensor,
        context_y: torch.Tensor,
        query_x: torch.Tensor
    ) -> torch.Tensor:
        """
        Prepare input in the format expected by Transformer.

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
