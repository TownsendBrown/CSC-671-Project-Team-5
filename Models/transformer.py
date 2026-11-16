# transformer
"""Transformer on raw signals: 8-step patches + CLS token."""
import torch
import torch.nn as nn


class Transformer(nn.Module):
    def __init__(self, n_channels=9, seq_len=128, n_classes=6, hidden=64, layers=2,
                 dropout=0.1, heads=4, patch=8):
        super().__init__()
        assert seq_len % patch == 0
        self.patch, self.seq_len = patch, seq_len
        self.embed = nn.Linear(n_channels * patch, hidden)
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        self.pos = nn.Parameter(torch.randn(1, seq_len // patch + 1, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=2 * hidden,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        B, C, T = x.shape
        tokens = x.transpose(1, 2).reshape(B, T // self.patch, self.patch * C)
        h = torch.cat([self.cls.expand(B, -1, -1), self.embed(tokens)], dim=1) + self.pos
        h = self.encoder(h)
        return self.head(self.norm(h[:, 0]))