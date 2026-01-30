from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any
import torch
import torch.nn as nn

from .backbone import BackboneConfig, build_backbone
from .proprio import ProprioEncoder
from .fusion import FusionMLP
from .flow_head import FlowActionHead, sample_euler

@dataclass
class PolicyConfig:
    num_cameras: int
    image_size: int
    proprio_dim: int
    action_dim: int
    action_horizon: int
    exec_horizon: int
    cond_dim: int
    flow_steps: int
    backbone: BackboneConfig
    train_time_samples: int = 1 

class VLAPolicy(nn.Module):
    """
    End-to-end VLA policy:
      images (B,Nc,T,3,H,W), T=1 by default, proprio (B,P), instruction List[str]
        -> cond (B,Dc)
        -> FlowActionHead sampling -> action (B,Ta*A)
    """
    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = build_backbone(cfg.backbone)

        vision_dim = int(self.backbone.out_dim)
        text_dim = int(self.backbone.out_dim)

        self.proprio_enc = ProprioEncoder(cfg.proprio_dim, cfg.cond_dim)
        self.fusion = FusionMLP(in_dim=(cfg.num_cameras * vision_dim + text_dim + cfg.cond_dim),
                                cond_dim=cfg.cond_dim)
        self.flat_action_dim = cfg.action_horizon * cfg.action_dim
        self.flow_head = FlowActionHead(action_dim=self.flat_action_dim, cond_dim=cfg.cond_dim)

    def encode_conditioning(self, images: torch.Tensor, proprio: torch.Tensor, instruction: List[str]) -> torch.Tensor:
        """
        images: (B, Nc, T, 3, H, W)
        proprio: (B, P)
        instruction: List[str] length B
        returns: cond (B, Dc)
        """
        device = images.device
        B, Nc, T, C, H, W = images.shape
        assert Nc == self.cfg.num_cameras, f"Nc mismatch: got {Nc}, expected {self.cfg.num_cameras}"
        assert C == 3, f"Expected 3-channel images, got C={C}"

        # Flatten cameras+time for backbone: (B*Nc*T, 3, H, W)
        x = images.reshape(B * Nc * T, C, H, W)

        # Encode all frames/cams: (B*Nc*T, Dv_actual)
        feat = self.backbone.encode_image(x)
        assert feat.dim() == 2 and feat.shape[0] == B * Nc * T, (
            f"encode_image must return (B*Nc*T, Dv). Got {tuple(feat.shape)}"
        )

        # Infer Dv from the actual output (never assume cfg/backbone.out_dim is correct)
        Dv = feat.shape[-1]

        # Reshape back: (B, Nc, T, Dv)
        feat = feat.view(B, Nc, T, Dv)

        # Pool over time: (B, Nc, Dv)
        feat = feat.mean(dim=2)

        # Concat cameras: (B, Nc*Dv)
        vis = feat.reshape(B, Nc * Dv)

        # Text + proprio encodings
        txt = self.backbone.encode_text(instruction, device=device)  # (B, Dt)
        assert txt.shape[0] == B, f"encode_text batch mismatch: got {txt.shape[0]}, expected {B}"

        prop = self.proprio_enc(proprio)  # (B, Dc)
        assert prop.shape[0] == B, f"proprio_enc batch mismatch: got {prop.shape[0]}, expected {B}"

        # Fuse
        fused_inp = torch.cat([vis, txt, prop], dim=-1)
        cond = self.fusion(fused_inp)

        return cond

    @torch.no_grad()
    def act(self, images, proprio, instruction):
        cond = self.encode_conditioning(images, proprio, instruction)
        flat = sample_euler(self.flow_head, cond, steps=self.cfg.flow_steps)  # (B,Ta*A)
        chunk = flat.view(images.shape[0], self.cfg.action_horizon, self.cfg.action_dim)  # (B,Ta,A)
        return chunk[:, : self.cfg.exec_horizon]  # (B,Te,A)


    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        # forward returns dict for training
        images = batch["images"]
        proprio = batch["proprio"]
        instr = batch["instruction"]
        device = images.device

        cond = self.encode_conditioning(images, proprio, instr)  # (B,Dc)

        B = images.shape[0]
        K = int(getattr(self.cfg, "train_time_samples", 1))
        if K < 1:
            raise ValueError(f"train_time_samples must be >= 1, got {K}")

        # target action chunk -> flattened (B, Ta*A)
        x0 = batch["action"].to(device).reshape(B, -1)           # (B,D)
        D = x0.shape[1]

        # noise endpoint x1 ~ N(0,I)
        x1 = torch.randn((B, D), device=device)                  # (B,D)

        if K == 1:
            t = torch.rand((B,), device=device)                  # (B,)
            x_t = (1 - t)[:, None] * x0 + t[:, None] * x1        # (B,D)
            v_pred = self.flow_head(x_t, t, cond)                # (B,D)
            u_t = x1 - x0                                        # (B,D)
            return {"v_pred": v_pred, "u_t": u_t}

        # --- K>1: multi-time supervision (flatten to B*K for unchanged loss) ---
        # t: (B,K)
        t = torch.rand((B, K), device=device)

        # Expand tensors to (B,K,D)
        x0_bkd = x0[:, None, :].expand(B, K, D)
        x1_bkd = x1[:, None, :].expand(B, K, D)
        t_bkd  = t[:, :, None]

        x_t = (1 - t_bkd) * x0_bkd + t_bkd * x1_bkd             # (B,K,D)

        # Flatten to (B*K, D) for a single head call
        x_t_flat = x_t.reshape(B * K, D)
        t_flat = t.reshape(B * K)                               # (B*K,)
        cond_flat = cond[:, None, :].expand(B, K, cond.shape[1]).reshape(B * K, cond.shape[1])

        v_pred = self.flow_head(x_t_flat, t_flat, cond_flat)    # (B*K,D)

        # u_t is constant in this straight-line FM setup
        u_t = (x1 - x0)[:, None, :].expand(B, K, D).reshape(B * K, D)

        return {"v_pred": v_pred, "u_t": u_t}
