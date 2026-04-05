"""
Scale 1 — Cell-Level Model for rejection classification.

CellLevelEncoder: maps single-cell gene expression → cell embedding.
SampleLevelAggregator: attention-based aggregation of cell embeddings
into a single biopsy-level embedding (Multiple Instance Learning).
"""

import torch
import torch.nn as nn


class CellLevelEncoder(nn.Module):
    """
    Encodes a single cell's gene expression vector into a dense embedding.

    Input: normalized gene expression vector (dim = n_HVGs, typically ~3000)
    Output: cell embedding (dim = embedding_dim)
    """

    def __init__(self, n_genes: int = 3000, embedding_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_genes, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor of shape (n_cells, n_genes)

        Returns
        -------
        Tensor of shape (n_cells, embedding_dim)
        """
        return self.encoder(x)


class SampleLevelAggregator(nn.Module):
    """
    Attention-based aggregation of variable-length cell embeddings
    into a single biopsy-level embedding.

    Analogous to attention-based MIL pooling in computational pathology.
    The attention mechanism learns which cells are most informative
    for the downstream prediction.
    """

    def __init__(self, embedding_dim: int = 256):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, cell_embeddings: torch.Tensor) -> tuple:
        """
        Parameters
        ----------
        cell_embeddings : Tensor of shape (n_cells, embedding_dim)

        Returns
        -------
        biopsy_embedding : Tensor of shape (embedding_dim,)
        attn_weights : Tensor of shape (n_cells, 1)
        """
        attn_weights = torch.softmax(self.attention(cell_embeddings), dim=0)
        biopsy_embedding = (attn_weights * cell_embeddings).sum(dim=0)
        return biopsy_embedding, attn_weights
