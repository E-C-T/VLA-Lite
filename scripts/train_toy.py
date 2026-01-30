from __future__ import annotations

import argparse
import torch
from torch.utils.data import DataLoader

from vla_lite.training.utils import load_config, get_device
from vla_lite.models.policy import VLAPolicy, PolicyConfig
from vla_lite.models.backbone import BackboneConfig
from vla_lite.data.toy_dataset import ToyVLADataset, ToySpec
from vla_lite.data.collate import collate_batch
from vla_lite.training.train import train_one_epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--backbone", default=None, help="override backbone type: openclip|dummy")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.backbone is not None:
        cfg["backbone"]["type"] = args.backbone

    device = get_device()
    print(f"device: {device}")

    # Model config
    bcfg = BackboneConfig(**cfg["backbone"])
    pcfg = PolicyConfig(
        num_cameras=cfg["num_cameras"],
        image_size=cfg["image_size"],
        proprio_dim=cfg["proprio_dim"],
        action_dim=cfg["action_dim"],
        action_horizon=cfg["action_horizon"],
        exec_horizon=cfg["exec_horizon"],
        cond_dim=cfg["cond_dim"],
        flow_steps=cfg["flow_steps"],
        train_time_samples=int(cfg.get("train_time_samples", 1)), 
        backbone=bcfg,
    )

    model = VLAPolicy(pcfg).to(device)

    # Toy dataset
    spec = ToySpec(
        num_cameras=cfg["num_cameras"],
        num_frames=cfg["frames"],
        image_size=cfg["image_size"],
        proprio_dim=cfg["proprio_dim"],
        action_dim=cfg["action_dim"],
        action_horizon=cfg["action_horizon"],
        vocab=[
            "pick up the block",
            "place the block on the target",
            "open the gripper",
            "close the gripper",
        ],
    )
    ds = ToyVLADataset(n=32, spec=spec, seed=0)

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
        pin_memory=(device.type == "cuda"),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for e in range(args.epochs):
        avg_loss = train_one_epoch(model, dl, opt, device)
        print(f"epoch {e+1}/{args.epochs}  loss={avg_loss:.6f}")

    # Sample shape check
    batch = next(iter(dl))
    batch_t = {
        "images": batch["images"].to(device),
        "proprio": batch["proprio"].to(device),
        "instruction": batch["instruction"],
        "action": batch["action"].to(device),
    }
    with torch.no_grad():
        act = model.act(batch_t["images"], batch_t["proprio"], batch_t["instruction"])
    print("sampled action chunk:", tuple(act.shape), "(B,Te,A)")


if __name__ == "__main__":
    main()
