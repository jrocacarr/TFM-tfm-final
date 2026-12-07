"""Sequence regressors used in the weekly deep-learning experiments."""
from __future__ import annotations

import torch
from torch import nn


class MLPRegressor(nn.Module):
    """Feed-forward baseline over a flattened fixed-length input window."""

    def __init__(self, n_features: int, sequence_length: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        if sequence_length < 1:
            raise ValueError("sequence_length ha de ser positiu.")
        self.encoder = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(sequence_length * n_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, max(1, hidden // 2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(1, hidden // 2), 1),
        )
        self.sequence_length = sequence_length

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        if x.shape[1] != self.sequence_length:
            raise ValueError(
                f"MLP espera {self.sequence_length} passos temporals; ha rebut {x.shape[1]}."
            )
        prediction = self.head(self.encoder(x)).squeeze(-1)
        return (prediction, None) if return_attention else prediction


class GRURegressor(nn.Module):
    """GRU sequence encoder with a regression head."""

    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, max(1, hidden // 2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(1, hidden // 2), 1),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        output, _ = self.gru(x)
        prediction = self.head(output[:, -1]).squeeze(-1)
        return (prediction, None) if return_attention else prediction


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, max(1, hidden // 2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(1, hidden // 2), 1),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        output, _ = self.lstm(x)
        prediction = self.head(output[:, -1]).squeeze(-1)
        return (prediction, None) if return_attention else prediction


class _AttentionBlock(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=heads, dropout=dropout, batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        attended, weights = self.attention(
            x, x, x,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        x = self.norm1(x + self.dropout(attended))
        x = self.norm2(x + self.dropout(self.feed_forward(x)))
        return x, weights if return_attention else None


class TransformerRegressor(nn.Module):
    """Small Transformer encoder with learnable positional information."""

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        max_length: int = 128,
    ):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model ha de ser divisible pel nombre de caps d'atenció.")
        self.proj = nn.Linear(n_features, d_model)
        self.position = nn.Parameter(torch.zeros(1, max_length, d_model))
        nn.init.normal_(self.position, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([
            _AttentionBlock(d_model, heads, dropout) for _ in range(layers)
        ])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.max_length = max_length

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        length = x.shape[1]
        if length > self.max_length:
            raise ValueError(f"La seqüència ({length}) supera max_length ({self.max_length}).")
        z = self.proj(x) + self.position[:, :length]
        attentions = []
        for block in self.blocks:
            z, weights = block(z, return_attention=return_attention)
            if weights is not None:
                attentions.append(weights)
        prediction = self.head(z[:, -1]).squeeze(-1)
        if return_attention:
            attention = torch.stack(attentions).mean(dim=0) if attentions else None
            return prediction, attention
        return prediction


def build_deep_model(name: str, n_features: int, config: dict, sequence_length: int):
    hidden = int(config.get("hidden", 64))
    dropout = float(config.get("dropout", 0.2))
    layers = int(config.get("layers", 2))

    if name == "mlp":
        return MLPRegressor(n_features, sequence_length, hidden, dropout)
    if name == "gru":
        return GRURegressor(n_features, hidden, layers, dropout)
    if name == "lstm":
        return LSTMRegressor(n_features, hidden, layers, dropout)
    if name == "transformer":
        return TransformerRegressor(
            n_features=n_features,
            d_model=int(config.get("d_model", 64)),
            heads=int(config.get("heads", 4)),
            layers=layers,
            dropout=float(config.get("dropout", 0.1)),
            max_length=max(int(sequence_length), int(config.get("max_length", 128))),
        )
    raise ValueError("name ha de ser 'mlp', 'gru', 'lstm' o 'transformer'.")
