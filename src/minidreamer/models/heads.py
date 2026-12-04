from __future__ import annotations

from torch import nn
from minidreamer.models.norms import hidden_layers


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256, mlp_norm: str = "none", mlp_activation: str = "elu") -> None:
        super().__init__()
        self.net = nn.Sequential(
            *hidden_layers(in_dim, hidden_dim, mlp_norm, mlp_activation),
            *hidden_layers(hidden_dim, hidden_dim, mlp_norm, mlp_activation),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class RewardHead(MLPHead):
    def __init__(self, in_dim: int, hidden_dim: int = 256, mlp_norm: str = "none", mlp_activation: str = "elu") -> None:
        super().__init__(in_dim=in_dim, out_dim=1, hidden_dim=hidden_dim, mlp_norm=mlp_norm, mlp_activation=mlp_activation)


class DoneHead(MLPHead):
    def __init__(self, in_dim: int, hidden_dim: int = 256, mlp_norm: str = "none", mlp_activation: str = "elu") -> None:
        super().__init__(in_dim=in_dim, out_dim=1, hidden_dim=hidden_dim, mlp_norm=mlp_norm, mlp_activation=mlp_activation)

