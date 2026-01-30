from __future__ import annotations
import torch
import torch.nn as nn

class ProprioEncoder(nn.Module):
    def __init__(self, proprio_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(proprio_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, proprio: torch.Tensor) -> torch.Tensor:
        return self.net(proprio)
