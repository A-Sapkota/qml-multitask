from typing import List, Tuple
import hashlib
import numpy as np
import torch
import torch.nn as nn

class MultiScaleConv1D(nn.Module):
    """Simple multi scale 1D conv for text features. Mirrors Eq. (1) at a high level.
Input: tensor of shape [B, T, E]
Output: tensor of shape [B, K*channels]
"""
    def __init__(self, embedding_dim: int, kernel_sizes: List[int], channels: int):
        super().__init__()
        self.convs = nn.ModuleList([
        nn.Conv1d(in_channels=embedding_dim, out_channels=channels, kernel_size=k)
        for k in kernel_sizes
        ])
        self.act = nn.ReLU()


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, E] -> [B, E, T]
        x = x.transpose(1, 2)
        outs = []
        for conv in self.convs:
            y = self.act(conv(x)) # [B, C, T']
            y, _ = torch.max(y, dim=2) # global max pool -> [B, C]
            outs.append(y)
        return torch.cat(outs, dim=1) # [B, C*len(kernels)]




class HashVectorizer:
    """Hash Vectorization as in Table 3. Maps tokens to a fixed D-dimensional vector.
    Use a stable hash (sha1) to avoid interpreter randomness.
    """
    def __init__(self, dim: int = 2 ** 16):
        self.dim = dim


    def _index(self, token: str) -> int:
        h = hashlib.sha1(token.encode("utf-8")).hexdigest()
        return int(h, 16) % self.dim


    def transform(self, batch_tokens: List[List[str]]) -> np.ndarray:
        X = np.zeros((len(batch_tokens), self.dim), dtype=np.float32)
        for i, tokens in enumerate(batch_tokens):
            for tok in tokens:
                j = self._index(tok)
                X[i, j] += 1.0
        return X




def averaged_vectors(X_hash: np.ndarray, weights: np.ndarray = None) -> np.ndarray:
    """Eqs. (19) and (20) approximated on hash vectors.
    Returns avg and wavg for each sample, then F = avg + wavg + b1 (bias term folded later).
    """
    # Normalize term frequencies per sample
    norms = np.maximum(X_hash.sum(axis=1, keepdims=True), 1e-8)
    X_norm = X_hash / norms
    avg = X_norm
    if weights is None:
        wavg = X_norm # ci = 1 as in text
    else:
        wavg = (X_hash * weights) / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    F = avg + wavg
    return F