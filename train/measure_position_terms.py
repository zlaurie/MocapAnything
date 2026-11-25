# The position-only loss terms (utils/loss.compute_position_loss) on some train batches with the
# starting weights (train.pretrain_ckpt, or --ckpt), no update: to set train.weight.dir_wt /
# rot_acc_wt so that each new term is a chosen share of the total. Each term unweighted (weight
# 1), averaged over the batches (drawn as in training: data.lean_weight applies). Also a check,
# "solved": the same terms for rotations solved frame by frame on the target itself
# (solve_frame_rotations, no model). The solver aligns each joint with one child and compromises
# on the others (pelvis vs hips and spine, neck vs shoulders and head), so its pos isn't a lower
# bound (the model can do better); but on the dir bones (one child each, or the solver's chosen
# one) its dir should be near 0: the FK, offsets and masks agree with the target. Its rot_acc
# means nothing (frame by frame solutions jitter).
#   python -m train.measure_position_terms --config configs/train/train_pose2rot_positions_dir.yaml [--batches 50]
import argparse
import random

import numpy as np
import torch

from data.positions_dataset import PositionsWindowDataset, collate_positions
from data.positions_json import solve_frame_rotations
from train.pose2rot import load_pretrain_strict
from utils.config_utils import instantiate_from_config, load_yaml_config
from utils.loss import compute_position_loss, get_loss_fn

TERMS = ("loss_pos", "loss_pos_vel", "loss_rot_acc", "loss_dir")
UNIT_WEIGHTS = {"pos_wt": 1.0, "pos_vel_wt": 1.0, "rot_acc_wt": 1.0, "dir_wt": 1.0}


def solved_rot6d(dataset, item, J_max):
    """[W, J_max, 6] rotations solved on the item's target positions, frame by frame (padding: identity)."""
    clip = next(c for c in dataset.clips if item["rel"].startswith(c["base"]["rel"] + "@"))
    rot = np.tile(np.array([1, 0, 0, 0, 1, 0], dtype=np.float32), (item["W"], J_max, 1))
    J = item["J"]
    for t, frame in enumerate(item["target_position"]):
        rot[t, :J] = solve_frame_rotations(clip["offsets"], clip["parents"], frame, clip["fold"])
    return rot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", default=None, help="default: train.pretrain_ckpt")
    parser.add_argument("--batches", type=int, default=50)
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    train_cfg, data_cfg = cfg["train"], cfg["data"]
    weight_cfg = {**train_cfg["weight"], **UNIT_WEIGHTS}
    if not data_cfg.get("dir_bones"):
        raise RuntimeError("data.dir_bones is empty: no direction term to measure")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # step 1: the model with the starting weights, and the train windows
    model = instantiate_from_config(cfg["model"]).to(device).eval()
    load_pretrain_strict(model, args.ckpt or train_cfg["pretrain_ckpt"])
    dataset = PositionsWindowDataset(data_cfg, "train", data_cfg["seq_len"])
    pos_fn = get_loss_fn(train_cfg["loss"].get("pos_loss_type", "smooth_l1"))

    # step 2: the terms, model and solved, per batch of one window
    sums = {"model": dict.fromkeys(TERMS, 0.0), "solved": dict.fromkeys(TERMS, 0.0)}
    with torch.no_grad():
        for _ in range(args.batches):
            item = dataset[random.randrange(len(dataset))]   # random window (as an epoch draws them)
            batch = collate_positions([item])
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            J_max = batch["joint_mask"].shape[1]
            outputs = {"model": {"pred_rot6d": model(batch)["pred_rot6d"].float()},
                       "solved": {"pred_rot6d": torch.from_numpy(solved_rot6d(dataset, item, J_max))[None].to(device)}}
            for name, out in outputs.items():
                _, terms = compute_position_loss(out, batch, weight_cfg, pos_fn)
                for k in TERMS:
                    sums[name][k] += float(terms[k]) / args.batches

    # step 3: the weights giving each new term its share of the total
    for name, terms in sums.items():
        print(f"{name}: " + ", ".join(f"{k} {v:.4g}" for k, v in terms.items()))
    terms = sums["model"]
    base = train_cfg["weight"].get("pos_wt", 1.0) * terms["loss_pos"] + train_cfg["weight"].get("pos_vel_wt", 1.0) * terms["loss_pos_vel"]
    print(f"pos + pos_vel (config weights): {base:.4g}")
    for share in (0.2, 0.25, 1 / 3):
        print(f"  dir_wt for dir at {share:.0%} of the total: {share / (1 - share) * base / terms['loss_dir']:.3g}")
    for share in (0.02, 0.05):
        print(f"  rot_acc_wt for rot_acc at {share:.0%} of the total: {share / (1 - share) * base / terms['loss_rot_acc']:.3g}")
    w = train_cfg["weight"]
    total = base + w.get("dir_wt", 0.0) * terms["loss_dir"] + w.get("rot_acc_wt", 0.0) * terms["loss_rot_acc"]
    print(f"with the config's dir_wt {w.get('dir_wt', 0.0)} / rot_acc_wt {w.get('rot_acc_wt', 0.0)}: dir "
          f"{w.get('dir_wt', 0.0) * terms['loss_dir'] / total:.0%}, rot_acc {w.get('rot_acc_wt', 0.0) * terms['loss_rot_acc'] / total:.0%} of the total")


if __name__ == "__main__":
    main()
