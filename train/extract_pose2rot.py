### extract_pose2rot.py ###
# Extract the pos2rot half of the released end-to-end checkpoint into a standalone pose2rot
# checkpoint ({"model_state": ...}, the format train/pose2rot.py saves and loads), so it can be
# fine-tuned with train.pose2rot (train.pretrain_ckpt) and used by inference.pose2rot.
#
# The result is checked by loading it strictly into a model built from --config: every weight
# must be present with the right shape. Fine-tune with the same model.params (released recipe:
# decoder_layers 8, num_memory -1), or the weights will not fit.
#
#   python -m train.extract_pose2rot
import argparse
import os

import torch

from utils.config_utils import load_yaml_config, instantiate_from_config
from inference.pose2rot import load_pose2rot_state_dict


def main():
    ap = argparse.ArgumentParser(description="Extract pose2rot weights from a video2pose2rot checkpoint")
    ap.add_argument("--input", default="./checkpoints/video2pos2rot_epoch60.pt", help="end-to-end checkpoint")
    ap.add_argument("--output", default="./checkpoints/pose2rot_released.pt", help="standalone pose2rot checkpoint to write")
    ap.add_argument("--config", default="configs/inference/inference_pose2rot_from_pos.yaml",
                    help="config whose model block describes the pose2rot architecture (used to verify)")
    args = ap.parse_args()

    state = load_pose2rot_state_dict(args.input)
    model = instantiate_from_config(load_yaml_config(args.config)["model"])
    model.load_state_dict(state, strict=True)   # raises if any weight is missing, extra or mis-shaped

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save({"model_state": state, "source": os.path.basename(args.input)}, args.output)
    n = sum(v.numel() for v in state.values())
    print(f"wrote {args.output}: {len(state)} tensors, {n:,} parameters (verified against {args.config})")


if __name__ == "__main__":
    main()
