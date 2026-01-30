from __future__ import annotations
from typing import Any, Dict, List
import torch

def collate_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    images = torch.stack([b["images"] for b in batch], dim=0)   # (B,Nc,T,3,H,W)
    proprio = torch.stack([b["proprio"] for b in batch], dim=0) # (B,P)
    action = torch.stack([b["action"] for b in batch], dim=0)   # (B,Ta,A)
    instruction = [b["instruction"] for b in batch]             # List[str]
    return {"images": images, "proprio": proprio, "instruction": instruction, "action": action}
