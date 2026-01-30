from __future__ import annotations
import argparse
from torch.utils.data import DataLoader

from vla_lite.training.utils import load_config, get_device
from vla_lite.models.policy import VLAPolicy, PolicyConfig
from vla_lite.models.backbone import BackboneConfig
from vla_lite.data.toy_dataset import ToyVLADataset, ToySpec
from vla_lite.data.collate import collate_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--backbone", default=None, help="override backbone type: openclip|dummy")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.backbone is not None:
        cfg["backbone"]["type"] = args.backbone

    device = get_device()
    print(f"device: {device}")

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
        backbone=bcfg,
    )
    model = VLAPolicy(pcfg).to(device)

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

    ds = ToyVLADataset(n=8, spec=spec, seed=0)
    dl = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_batch)

    batch = next(iter(dl))
    batch_t = {
        "images": batch["images"].to(device),
        "proprio": batch["proprio"].to(device),
        "instruction": batch["instruction"],
        "action": batch["action"].to(device),
    }

    out = model(batch_t)
    print("v_pred (B,Ta*A):", tuple(out["v_pred"].shape))
    print("u_t    (B,Ta*A):", tuple(out["u_t"].shape))

    act = model.act(batch_t["images"], batch_t["proprio"], batch_t["instruction"])
    print("action(sample) (B,Te,A):", tuple(act.shape))


if __name__ == "__main__":
    main()
