from __future__ import annotations
import torch

def flow_matching_loss(v_pred: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
    # MSE on vector field
    return torch.mean((v_pred - u_t) ** 2)
