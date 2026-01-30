from dataclasses import dataclass
from typing import Any, Dict, List
import torch
from torch.utils.data import Dataset

@dataclass
class ToySpec:
    num_cameras: int
    num_frames: int
    image_size: int
    proprio_dim: int
    action_dim: int         
    action_horizon: int     
    vocab: List[str]

class ToyVLADataset(Dataset):
    """
    Synthetic dataset to prove end-to-end shape correctness.

    Each sample:
      - images: (Nc, T, 3, H, W) float32
      - proprio: (P,) float32
      - instruction: str
      - action: (Ta, A) float32  (Δq chunk)
    """
    def __init__(self, n: int, spec: ToySpec, seed: int = 0):
        self.n = n
        self.spec = spec
        g = torch.Generator().manual_seed(seed)

        # (N, Nc, T, 3, H, W)
        self._images = torch.rand((n, spec.num_cameras, spec.num_frames, 3, spec.image_size, spec.image_size), generator=g)
        self._proprio = torch.randn((n, spec.proprio_dim), generator=g)

        # small Δq chunk
        self._action = 0.05 * torch.randn((n, spec.action_horizon, spec.action_dim), generator=g)

        self._instr = [spec.vocab[i % len(spec.vocab)] for i in range(n)]

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "images": self._images[idx],      # (Nc,T,3,H,W)
            "proprio": self._proprio[idx],    # (P,)
            "instruction": self._instr[idx],  # str
            "action": self._action[idx],      # (Ta,A)
        }
    
