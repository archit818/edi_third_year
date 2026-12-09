"""
PyTorch regression MLP for the Ames Housing SalePrice dataset.
"""
import torch
import torch.nn as nn


class AmesPriceNet(nn.Module):
    """
    Deep tabular regression network predicting standardized log1p(SalePrice).
    Uses LayerNorm so any mini-batch size (including coalesced or final batches) works safely.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
