"""Token and positional embeddings for the VaindAI decoder."""

from __future__ import annotations

import torch
from torch import nn


class TokenPositionEmbedding(nn.Module):
    """Combine learned token embeddings with learned absolute positions.

    Input token IDs have shape (batch_size, sequence_length). The returned
    tensor has shape (batch_size, sequence_length, embedding_dim).
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        max_seq_len: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0.0, 1.0).")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len

        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return token and position embeddings for a batch of sequences."""
        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape (batch_size, sequence_length)."
            )

        sequence_length = token_ids.shape[1]
        if sequence_length == 0:
            raise ValueError("sequence_length must be greater than zero.")
        if sequence_length > self.max_seq_len:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds "
                f"max_seq_len {self.max_seq_len}."
            )

        positions = torch.arange(sequence_length, device=token_ids.device)
        token_vectors = self.token_embedding(token_ids)
        position_vectors = self.position_embedding(positions).unsqueeze(0)
        return self.dropout(token_vectors + position_vectors)
