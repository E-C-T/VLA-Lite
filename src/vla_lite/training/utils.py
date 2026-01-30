from __future__ import annotations
from pathlib import Path
import yaml
import torch

def load_config(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
