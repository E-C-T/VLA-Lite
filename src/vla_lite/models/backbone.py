from __future__ import annotations
from dataclasses import dataclass
from typing import List
import torch
import torch.nn as nn


@dataclass
class BackboneConfig:
    type: str = "openclip"  # openclip | dummy
    model_name: str = "ViT-B-16"
    pretrained: str = "laion2b_s34b_b88k"
    out_dim: int = 512  # used for dummy; openclip will override by inspection


class DummyBackbone(nn.Module):
    """
    Offline-safe backbone: deterministic shape-correct embeddings.
    NOT semantically meaningful; exists to keep repo runnable without downloads.
    Contract:
      encode_image: (N,3,H,W) -> (N,D)
      encode_text:  (B,) strings -> (B,D)
    """
    def __init__(self, out_dim: int = 512):
        super().__init__()
        assert out_dim >= 3
        self._out_dim = out_dim

    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        # images: (N,3,H,W) -> (N,3) mean RGB -> pad to (N,D)
        x = images.mean(dim=(-1, -2))  # (N,3)
        pad = torch.zeros((x.shape[0], self._out_dim - 3), device=x.device, dtype=x.dtype)
        return torch.cat([x, pad], dim=-1)

    @torch.no_grad()
    def encode_text(self, texts: List[str], device: torch.device) -> torch.Tensor:
        # simple hashed one-hot (deterministic)
        B = len(texts)
        out = torch.zeros((B, self._out_dim), device=device, dtype=torch.float32)
        for i, s in enumerate(texts):
            h = abs(hash(s)) % self._out_dim
            out[i, h] = 1.0
        return out

    @property
    def out_dim(self) -> int:
        return self._out_dim


class OpenCLIPBackbone(nn.Module):
    """
    Uses OpenCLIP for image/text embeddings.
    Contract:
      encode_image: (N,3,H,W) -> (N,D)
      encode_text:  List[str] -> (B,D)
    Notes:
      - Assumes images are already resized to the model resolution.
      - For this take-home we skip OpenCLIP's preprocess pipeline; toy data is fine.
    """
    def __init__(self, model_name: str, pretrained: str):
        super().__init__()
        import open_clip

        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        tokenizer = open_clip.get_tokenizer(model_name)

        self.model = model
        self.tokenizer = tokenizer
        self.model.eval()

        # infer embedding dim robustly
        # OpenCLIP models typically expose `text_projection` or `visual.proj`
        with torch.no_grad():
            dummy_img = torch.zeros((1, 3, 224, 224))
            emb = self.model.encode_image(dummy_img)
            self._out_dim = int(emb.shape[-1])


    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        # move model to input device lazily (avoid device mismatch)
        if next(self.model.parameters()).device != images.device:
            self.model = self.model.to(images.device)
        return self.model.encode_image(images).float()

    @torch.no_grad()
    def encode_text(self, texts: List[str], device: torch.device) -> torch.Tensor:
        if next(self.model.parameters()).device != device:
            self.model = self.model.to(device)
        tokens = self.tokenizer(texts).to(device)
        return self.model.encode_text(tokens).float()

    @property
    def out_dim(self) -> int:
        return self._out_dim


def build_backbone(cfg: BackboneConfig) -> nn.Module:
    if cfg.type == "dummy":
        return DummyBackbone(out_dim=cfg.out_dim)
    if cfg.type == "openclip":
        return OpenCLIPBackbone(cfg.model_name, cfg.pretrained)
    raise ValueError(f"Unknown backbone type: {cfg.type}")
