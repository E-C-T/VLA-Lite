from __future__ import annotations
import torch
import torch.nn as nn
import math


def sinusoidal_t(t: torch.Tensor, dim: int) -> torch.Tensor:
    # t: (B,) -> (B,dim)
    device, dtype = t.device, t.dtype
    half = dim // 2
    inv_freq = torch.exp(
        torch.arange(0, half, device=device, dtype=dtype) * (-math.log(10000.0) / half)
    )
    args = t[:, None] * inv_freq[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros((t.shape[0], 1), device=device, dtype=dtype)], dim=-1)
    return emb


class FlowActionHead(nn.Module):
    """
    Toy conditional flow-matching vector field v_theta(x_t, t, cond) -> (B,A)

    - x_t: current noisy action state (B,A)
    - t: flow time in [0,1] (B,)
    - cond: conditioning vector (B, Dc)
    """
    def __init__(self, action_dim: int, cond_dim: int, time_dim: int = 64, hidden: int = 512):
        super().__init__()
        self.action_dim = action_dim
        self.cond_dim = cond_dim
        self.time_dim = time_dim
        self.net = nn.Sequential(
            nn.Linear(action_dim + cond_dim + time_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = sinusoidal_t(t, self.time_dim)
        inp = torch.cat([x_t, cond, t_emb], dim=-1)
        return self.net(inp)

def sample_euler(head: FlowActionHead, cond: torch.Tensor, steps: int = 16) -> torch.Tensor:
    """
    Euler integrate from t=1 -> 0.
    Returns x_0 (flattened action chunk if head.action_dim = Ta*A).
    """
    device = cond.device
    B = cond.shape[0]
    x = torch.randn((B, head.action_dim), device=device)  # x_1 ~ N(0,I)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)

    for k in range(steps):
        t = torch.full((B,), ts[k].item(), device=device)  # (B,)
        dt = ts[k + 1] - ts[k]                             # negative scalar tensor
        v = head(x, t, cond)                               # (B, action_dim)
        x = x + dt * v
    return x

def sample_heun(head: FlowActionHead, cond: torch.Tensor, steps: int = 16) -> torch.Tensor:
    """
    Heun / improved Euler (RK2) from t=1 -> 0.
    Returns x_0 (flattened action chunk if head.action_dim = Ta*A).
    """
    device = cond.device
    B = cond.shape[0]
    x = torch.randn((B, head.action_dim), device=device) 
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)

    for k in range(steps):
        t0 = ts[k]
        t1 = ts[k + 1]
        dt = t1 - t0
        t0b = torch.full((B,), t0.item(), device=device)
        t1b = torch.full((B,), t1.item(), device=device)

        k1 = head(x, t0b, cond)
        x_pred = x + dt * k1
        k2 = head(x_pred, t1b, cond)

        x = x + 0.5 * dt * (k1 + k2)
    return x


def sample_rk4(head: FlowActionHead, cond: torch.Tensor, steps: int = 16) -> torch.Tensor:
    """
    Classical RK4 (4th order) from t=1 -> 0.
    Returns x_0 (flattened action chunk if head.action_dim = Ta*A).
    """
    device = cond.device
    B = cond.shape[0]
    x = torch.randn((B, head.action_dim), device=device)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)

    for k in range(steps):
        t0 = ts[k]
        t1 = ts[k + 1]
        dt = t1 - t0
        half = 0.5 * dt

        t0b = torch.full((B,), t0.item(), device=device)
        tmidb = torch.full((B,), (t0 + 0.5 * dt).item(), device=device)
        t1b = torch.full((B,), t1.item(), device=device)

        k1 = head(x, t0b, cond)
        k2 = head(x + half * k1, tmidb, cond)
        k3 = head(x + half * k2, tmidb, cond)
        k4 = head(x + dt * k3, t1b, cond)

        x = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return x