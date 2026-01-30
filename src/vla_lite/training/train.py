from __future__ import annotations
from typing import Dict, Any
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import flow_matching_loss

def train_one_epoch(model, loader: DataLoader, optimizer, device: torch.device) -> float:
    model.train()
    total = 0.0
    n = 0
    for batch in tqdm(loader, desc="train", leave=False):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = model(batch)
        loss = flow_matching_loss(out["v_pred"], out["u_t"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += float(loss.item())
        n += 1
    return total / max(n, 1)
