### loss.py ###
import torch
from typing import Callable, Dict, Any
from .common import apply_joint_mask
from .rotation import bvh_forward, rot6d_to_fk_positions, rot6d_to_rotmat_batch, rot6d_to_rotmat_tensor
from scipy.spatial.transform import Rotation as R
import numpy as np
import torch.nn as nn
import roma

def comp_geodesic(opt_mat: torch.Tensor, gt_mat: torch.Tensor):
    geodesic = roma.rotmat_geodesic_distance(
        opt_mat, gt_mat
    ).mean(-1) * 180 / np.pi  # in degrees
    geodesic = geodesic.reshape(len(geodesic), -1)
    geodesic = torch.mean(geodesic, dim=-1)
    return geodesic

def angle_L1(pred_rot6d, gt_rot6d, mask=None):
    # L1 mean angle error (degree)
    if isinstance(pred_rot6d, torch.Tensor):
        pred_rot6d = pred_rot6d.detach().cpu().numpy()
    if isinstance(gt_rot6d, torch.Tensor):
        gt_rot6d = gt_rot6d.detach().cpu().numpy()
    if mask is not None:
        pred_rot6d, gt_rot6d = apply_joint_mask(pred_rot6d, gt_rot6d, mask)
    pred_mat = rot6d_to_rotmat_batch(pred_rot6d)
    gt_mat = rot6d_to_rotmat_batch(gt_rot6d)
    angle_error = comp_geodesic(torch.from_numpy(pred_mat), torch.from_numpy(gt_mat)).cpu().numpy()
    return np.mean(angle_error)

def angle_velocity_L1(pred_rot6d, gt_rot6d, mask=None):
    B, F, J, _ = pred_rot6d.shape
    if isinstance(pred_rot6d, torch.Tensor):
        pred_rot6d = pred_rot6d.detach().cpu().numpy()
    if isinstance(gt_rot6d, torch.Tensor):
        gt_rot6d = gt_rot6d.detach().cpu().numpy()
    if mask is not None:
        pred_rot6d, gt_rot6d = apply_joint_mask(pred_rot6d, gt_rot6d, mask)
    pred_mat = rot6d_to_rotmat_batch(pred_rot6d)
    gt_mat = rot6d_to_rotmat_batch(gt_rot6d)
    # angle_error = comp_geodesic(torch.from_numpy(pred_mat), torch.from_numpy(gt_mat)).cpu().numpy()
    
    # relative rotation (velocity)
    pred_vel_matrix = pred_mat[:, 1:] @ pred_mat[:, :-1].transpose(0, 1, 2, 4, 3)
    gt_vel_matrix   = gt_mat[:, 1:] @ gt_mat[:, :-1].transpose(0, 1, 2, 4, 3)

    # error
    velocity_error_matrix = pred_vel_matrix @ gt_vel_matrix.transpose(0, 1, 2, 4, 3)

    # to rotvec
    _vel_flat = velocity_error_matrix.reshape(-1, 3, 3)
    if _vel_flat.shape[0] == 0:      # 空(无有效关节/帧<2):scipy R.from_matrix 会崩,返回 nan 交上游跳过
        return float("nan")
    vel_rotvec = R.from_matrix(
        _vel_flat
    ).as_rotvec()

    # print('vel_rotvec shape:', vel_rotvec.shape)

    # compute magnitude
    return np.linalg.norm(vel_rotvec, axis=-1).mean()

def rot6d_vel_loss(pred_rot6d, gt_rot6d, joint_mask, loss_fn):
    # pred/gt: [B,F,J,6], mask: [B,J]
    if pred_rot6d.size(1) < 2:
        return torch.tensor(0.0, device=pred_rot6d.device)
    v_pred = pred_rot6d[:, 1:] - pred_rot6d[:, :-1]  # [B,F-1,J,6]
    v_gt   = gt_rot6d[:, 1:] - gt_rot6d[:, :-1]
    return masked_loss(v_pred, v_gt, joint_mask, loss_fn)

def rot6d_acc_loss(pred_rot6d, gt_rot6d, joint_mask, loss_fn):
    # 二阶差分（加速度/jerk），可选
    if pred_rot6d.size(1) < 3:
        return torch.tensor(0.0, device=pred_rot6d.device)
    a_pred = pred_rot6d[:, 2:] - 2 * pred_rot6d[:, 1:-1] + pred_rot6d[:, :-2]  # [B,F-2,J,6]
    a_gt   = gt_rot6d[:, 2:] - 2 * gt_rot6d[:, 1:-1] + gt_rot6d[:, :-2]
    return masked_loss(a_pred, a_gt, joint_mask, loss_fn)

def expand_joint_mask_like(
    joint_mask: torch.Tensor,   # [B,J] or [B,T,J]
    target: torch.Tensor,       # [B,T,J,C] or [B,T,J]
) -> torch.Tensor:
    """
    Expands the joint_mask to match the shape of target for element-wise masking.
     - If joint_mask is [B,J], it will be expanded to [B,T,J,C] or [B,T,J] by unsqueezing and expanding.
     - If joint_mask is [B,T,J], it will be expanded to [B,T,J,C] by unsqueezing and expanding if target has 4 dims, or used as is if target has 3 dims.
     - The resulting mask will be boolean and can be used for element-wise multiplication with the target or loss tensor.
     - This function ensures that the mask is correctly broadcasted across the time and channel dimensions as needed.
    """
    assert joint_mask.dim() in [2, 3], f"joint_mask dim must be 2 or 3, got {joint_mask.dim()}"
    assert target.dim() in [3, 4], f"target dim must be 3 or 4, got {target.dim()}"

    if target.dim() == 4:
        # target: [B,T,J,C]
        if joint_mask.dim() == 2:
            mask = joint_mask.unsqueeze(1).unsqueeze(-1)  # [B,1,J,1]
            mask = mask.expand(target.shape[0], target.shape[1], target.shape[2], target.shape[3])
        else:
            mask = joint_mask.unsqueeze(-1)               # [B,T,J,1]
            mask = mask.expand(target.shape[0], target.shape[1], target.shape[2], target.shape[3])
    else:
        # target: [B,T,J]
        if joint_mask.dim() == 2:
            mask = joint_mask.unsqueeze(1)                # [B,1,J]
            mask = mask.expand(target.shape[0], target.shape[1], target.shape[2])
        else:
            mask = joint_mask                             # [B,T,J]

    return mask.bool()

def masked_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    joint_mask: torch.Tensor,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """
    Generic masked loss.

    Args:
        pred: predicted tensor of shape [B, F, J, C]
        target: ground truth tensor of shape [B, F, J, C]
        joint_mask: joint validity mask of shape [B, J] or [B, F, J]
        loss_fn: element-wise loss function returning tensor of shape [B, F, J, C]

    Returns:
        Mean masked loss across the batch.
    """
    loss_raw = loss_fn(pred, target)
    mask = expand_joint_mask_like(joint_mask, loss_raw).to(loss_raw.dtype)
    loss_masked = loss_raw * mask

    reduce_dims = tuple(range(1, loss_raw.dim()))
    valid_count = mask.sum(dim=reduce_dims).clamp(min=1.0)
    loss_per_sample = loss_masked.sum(dim=reduce_dims) / valid_count
    return loss_per_sample.mean()

def masked_mpjpe(
    pred: torch.Tensor,
    target: torch.Tensor,
    joint_mask: torch.Tensor,
) -> torch.Tensor:
    """
    pred, target: [B,T,J,3]
    joint_mask:   [B,J] or [B,F,J]
    """
    dist_err = torch.norm(pred - target, dim=-1)    # [B,T,J]
    mask = expand_joint_mask_like(joint_mask, dist_err).to(dist_err.dtype)
    valid_count = mask.sum(dim=(1, 2)).clamp(min=1.0)
    per_sample = (dist_err * mask).sum(dim=(1, 2)) / valid_count
    return per_sample.mean()


def masked_mpjve(
    pred: torch.Tensor,
    target: torch.Tensor,
    joint_mask: torch.Tensor,
) -> torch.Tensor:
    """
    MPJVE: Mean Per Joint Velocity Error.

    Computes the Euclidean error between joint velocity vectors
    of consecutive frames.

    Args:
        pred: predicted joint positions [B, F, J, 3]
        target: ground truth joint positions [B, F, J, 3]
        joint_mask: joint validity mask [B, J] or [B, F, J]

    Returns:
        Scalar MPJVE value.
    """

    if pred.size(1) < 2:
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

    pred_diff = pred[:, 1:] - pred[:, :-1]
    target_diff = target[:, 1:] - target[:, :-1]

    if joint_mask.dim() == 2:
        mask_t = joint_mask.unsqueeze(1).expand(-1, pred_diff.size(1), -1)
    else:
        mask_t = joint_mask[:, 1:] & joint_mask[:, :-1]

    dist_err = torch.norm(pred_diff - target_diff, dim=-1)   # [B,T-1,J]
    mask = expand_joint_mask_like(mask_t, dist_err).to(dist_err.dtype)
    valid_count = mask.sum(dim=(1, 2)).clamp(min=1.0)
    per_sample = (dist_err * mask).sum(dim=(1, 2)) / valid_count
    return per_sample.mean()


def get_loss_fn(loss_type: str):
    
    if loss_type == "l1":
        return nn.L1Loss(reduction="none")
    elif loss_type == "l2":
        return nn.MSELoss(reduction="none")
    elif loss_type == "smooth_l1":
        return nn.SmoothL1Loss(reduction="none")
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")


def pos_vel_loss(pred_pos, gt_pos, joint_mask, loss_fn):
    if pred_pos.size(1) < 2:
        return torch.tensor(0.0, device=pred_pos.device, dtype=pred_pos.dtype)

    v_pred = pred_pos[:, 1:] - pred_pos[:, :-1]
    v_gt   = gt_pos[:, 1:] - gt_pos[:, :-1]

    if joint_mask.dim() == 2:
        mask_t = joint_mask.unsqueeze(1).expand(-1, v_pred.size(1), -1)
    else:
        mask_t = joint_mask[:, 1:] & joint_mask[:, :-1]

    return masked_loss(v_pred, v_gt, mask_t, loss_fn)


# =========================================================
# branch-specific losses
# =========================================================
def compute_pose_losses(
    model_out: Dict[str, Any],
    batch: Dict[str, Any],
    weight_cfg: Dict[str, float],
    pose_criterion,
    pose_vel_criterion,
):
    pred_position = model_out["pred_position"]
    gt_position = batch["position"]

    joint_mask = batch["joint_mask"].bool()
    static_pos_mask = batch["static_pos_joint_mask"].bool()
    pos_joint_mask = joint_mask & (~static_pos_mask)

    loss_dict = {}

    loss_pose = masked_loss(pred_position, gt_position, pos_joint_mask, pose_criterion)
    loss_dict["loss_pose"] = loss_pose
    total = weight_cfg["pose_wt"] * loss_pose

    if weight_cfg["pose_vel_wt"] > 0:
        loss_pose_vel = pos_vel_loss(pred_position, gt_position, pos_joint_mask, pose_vel_criterion)
        loss_dict["loss_pose_vel"] = loss_pose_vel
        total = total + weight_cfg["pose_vel_wt"] * loss_pose_vel

    loss_dict["pose_total_loss"] = total
    return total, loss_dict

def compute_rot_loss(model_out, batch, weight_cfg, rot_criterion, vel_criterion, acc_criterion):
    joint_mask = batch["joint_mask"].bool()
    static_rot_mask = batch["static_rot_joint_mask"].bool()
    static_pos_mask = batch["static_pos_joint_mask"].bool()

    rot_joint_mask_for_loss = joint_mask & (~static_rot_mask)
    pos_joint_mask_for_loss = joint_mask & (~static_pos_mask)

    gt_rot6d = batch["rot6d_a"]
    target_pose = batch["position"]

    parents = batch["parent_a"]
    offsets = batch["offset_a"]
    global_scales = batch["global_scale"]

    pred_rot6d = model_out["pred_rot6d"]

    loss_dict = {}

    loss_rot = masked_loss(pred_rot6d, gt_rot6d, rot_joint_mask_for_loss, rot_criterion)
    loss_dict["loss_rot"] = loss_rot
    total_loss = weight_cfg["rot_wt"] * loss_rot

    if weight_cfg["vel_wt"] > 0:
        loss_vel = rot6d_vel_loss(pred_rot6d, gt_rot6d, rot_joint_mask_for_loss, vel_criterion)
        loss_dict["loss_vel"] = loss_vel
        total_loss = total_loss + weight_cfg["vel_wt"] * loss_vel

    if weight_cfg["acc_wt"] > 0:
        loss_acc = rot6d_acc_loss(pred_rot6d, gt_rot6d, rot_joint_mask_for_loss, acc_criterion)
        loss_dict["loss_acc"] = loss_acc
        total_loss = total_loss + weight_cfg["acc_wt"] * loss_acc

    if weight_cfg["fk_wt"] > 0:
        pred_pos = rot6d_to_fk_positions(pred_rot6d, offsets, parents, global_scales)
        loss_fk = masked_loss(
            pred_pos,
            target_pose,
            pos_joint_mask_for_loss,
            nn.SmoothL1Loss(reduction='none')
        )
        loss_dict["loss_fk"] = loss_fk
        total_loss = total_loss + weight_cfg["fk_wt"] * loss_fk

    if weight_cfg["root_wt"] > 0:
        root_mask = torch.zeros_like(joint_mask)
        root_mask[:, 0] = True
        loss_root = masked_loss(pred_rot6d, gt_rot6d, root_mask, rot_criterion)
        loss_dict["loss_root"] = loss_root
        total_loss = total_loss + weight_cfg["root_wt"] * loss_root

    # 对齐发布配方:root 关节的角速度 loss(rot6d 速度),权重 root_rot_v_wt
    if weight_cfg.get("root_rot_v_wt", 0.0) > 0:
        root_mask = torch.zeros_like(joint_mask)
        root_mask[:, 0] = True
        loss_root_rot_v = rot6d_vel_loss(pred_rot6d, gt_rot6d, root_mask, vel_criterion)
        loss_dict["loss_root_rot_v"] = loss_root_rot_v
        total_loss = total_loss + weight_cfg["root_rot_v_wt"] * loss_root_rot_v

    loss_dict["total_loss"] = total_loss
    return total_loss, loss_dict

def fk_positions_cm(pred_rot6d, batch):
    """FK of predicted rotations and the target positions, root-relative, in cm. Needs batch["pos_scale"]
    (meters per unit of batch["position"], data/positions_dataset.py). FK on offset_a is in units of
    1 / global_scale meters (data/positions_json.build_sample). Target: batch["target_position"] when
    there is one (the input with a curved spine, data.spine_target), else the input positions."""
    gs = batch["global_scale"].view(-1, 1, 1, 1)
    pred_pos = rot6d_to_fk_positions(pred_rot6d, batch["offset_a"], batch["parent_a"], batch["global_scale"]) * gs * 100
    target = batch["target_position"] if "target_position" in batch else batch["position"]
    target_pos = target * batch["pos_scale"].view(-1, 1, 1, 1) * 100
    return pred_pos, target_pos


def bone_vectors(pos, parents):
    """[B, F, J, 3] vector from each joint's parent to the joint (parents [B, J]; root / padding: their
    own position minus joint 0's, masked out by the callers)."""
    B, Fr, J, _ = pos.shape
    idx = parents.long().clamp(min=0)[:, None, :, None].expand(B, Fr, J, 3)
    return pos - torch.gather(pos, 2, idx)


def bone_direction_error(pred_pos, target_pos, parents, scale_cm):
    """[B, F, J, 3] difference of the unit bone directions, FK - target, times scale_cm. The FK bone
    lengths are the clip's (offsets), so this is the direction error only: about the angle in
    radians times scale_cm, the same per degree for a short bone as for a long one (the position
    loss counts a short bone's angle error by its small displacement)."""
    unit = lambda v: torch.nn.functional.normalize(v.float(), dim=-1, eps=1e-6)
    return scale_cm * (unit(bone_vectors(pred_pos, parents)) - unit(bone_vectors(target_pos, parents)))


def own_rest_directions(pred_rot6d, batch):
    """[B, F, J, 3] the predicted bone directions on the tracking's T-pose (data.own_rest, option C):
    each bone's direction is its parent joint's global rotation times its rest direction, and the
    global rotations don't depend on the rest offsets, so the model's rotations put on the
    tracking's rest directions (batch["own_rest_dir"]) instead of the rig's: the turn of each bone
    from the tracking's own rest. Root / padding: their rest direction (0), masked by the callers."""
    rotations = rot6d_to_rotmat_tensor(pred_rot6d.float())
    out = []
    for rotation, offset, parent, rest_dir in zip(rotations, batch["offset_a"], batch["parent_a"], batch["own_rest_dir"]):
        parent = parent.reshape(-1)
        global_rotation, _ = bvh_forward(rotation, torch.zeros_like(rotation[:, 0, :, 0]), offset.reshape(-1, 3).float(), parent)
        parent_rotation = global_rotation[:, parent.long().clamp(min=0)]   # [F, J, 3, 3]
        out.append(torch.einsum("fjab,jb->fja", parent_rotation, rest_dir.float()))
    return torch.stack(out, dim=0)


def own_rest_direction_error(pred_rot6d, target_pos, batch, scale_cm):
    """([B, F, J, 3] direction error, [B, F-1, J, 3] its frame-to-frame change) times scale_cm: the
    predicted bone directions on the tracking's T-pose (own_rest_directions) minus the target's unit
    bone directions. The tracked bone vs the tracking's rest, the avatar's bone (the same rotations)
    vs its rest: the constant shape difference between the two bodies is not in it, nor any bone
    length (unit directions on both sides)."""
    unit = lambda v: torch.nn.functional.normalize(v.float(), dim=-1, eps=1e-6)
    err = scale_cm * (own_rest_directions(pred_rot6d, batch) - unit(bone_vectors(target_pos, batch["parent_a"].reshape(target_pos.shape[0], -1))))
    return err, err[:, 1:] - err[:, :-1]


def own_rest_joint_mask(batch):
    """[B, J] bool: the joints with a bone from a kept parent (not the root, not padding)."""
    return batch["joint_mask"].bool() & (batch["parent_a"].reshape(batch["joint_mask"].shape[0], -1) >= 0)


def bone_angle_deg(pred_pos, target_pos, parents):
    """[B, F, J] angle (deg) between the FK and target bone directions (metric, not a loss)."""
    unit = lambda v: torch.nn.functional.normalize(v.float(), dim=-1, eps=1e-6)
    cos = (unit(bone_vectors(pred_pos, parents)) * unit(bone_vectors(target_pos, parents))).sum(-1)
    return torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))


def compute_position_loss(model_out, batch, weight_cfg, pos_criterion):
    """Position-only supervision (no ground-truth rotations): FK of the predicted rotations vs the input
    positions, in cm, plus their velocities; optional smoothness of the predicted rotations (rot_acc_wt:
    second difference of rot6d towards 0, nothing else constrains twist); optional bone directions
    (dir_wt: bone_direction_error on the joints of batch["dir_joint_mask"], data.dir_bones, L1, times
    dir_scale_cm), so that an angle error counts as much on a short bone (the spine) as on a long one;
    optional option C (own_rest_wt / own_rest_vel_wt, data.own_rest: own_rest_direction_error on
    every bone, L1, times dir_scale_cm, and its frame-to-frame change), with pos_wt / pos_vel_wt
    at 0 the whole loss (datalab-skeleton's src/pose2rot/FINETUNE_C.md)."""
    joint_mask = batch["joint_mask"].bool()
    pos_mask = joint_mask & (~batch["static_pos_joint_mask"].bool())
    rot_mask = joint_mask & (~batch["static_rot_joint_mask"].bool())
    pred_rot6d = model_out["pred_rot6d"]
    pred_pos, target_pos = fk_positions_cm(pred_rot6d, batch)

    loss_dict = {}
    loss_pos = masked_loss(pred_pos, target_pos, pos_mask, pos_criterion)
    loss_dict["loss_pos"] = loss_pos
    total_loss = weight_cfg.get("pos_wt", 1.0) * loss_pos

    if weight_cfg.get("pos_vel_wt", 0.0) > 0:
        loss_pos_vel = pos_vel_loss(pred_pos, target_pos, pos_mask, pos_criterion)
        loss_dict["loss_pos_vel"] = loss_pos_vel
        total_loss = total_loss + weight_cfg["pos_vel_wt"] * loss_pos_vel

    if weight_cfg.get("rot_acc_wt", 0.0) > 0 and pred_rot6d.size(1) >= 3:
        acc = pred_rot6d[:, 2:] - 2 * pred_rot6d[:, 1:-1] + pred_rot6d[:, :-2]
        loss_rot_acc = masked_loss(acc, torch.zeros_like(acc), rot_mask, nn.L1Loss(reduction='none'))
        loss_dict["loss_rot_acc"] = loss_rot_acc
        total_loss = total_loss + weight_cfg["rot_acc_wt"] * loss_rot_acc

    if weight_cfg.get("dir_wt", 0.0) > 0:
        if "dir_joint_mask" not in batch:
            raise RuntimeError("train.weight.dir_wt > 0 needs data.dir_bones (data/positions_dataset.py)")
        err = bone_direction_error(pred_pos, target_pos, batch["parent_a"], weight_cfg.get("dir_scale_cm", 10.0))
        loss_dir = masked_loss(err, torch.zeros_like(err), joint_mask & batch["dir_joint_mask"].bool(), nn.L1Loss(reduction='none'))
        loss_dict["loss_dir"] = loss_dir
        total_loss = total_loss + weight_cfg["dir_wt"] * loss_dir

    if weight_cfg.get("own_rest_wt", 0.0) > 0 or weight_cfg.get("own_rest_vel_wt", 0.0) > 0:
        if "own_rest_dir" not in batch:
            raise RuntimeError("train.weight.own_rest_wt / own_rest_vel_wt > 0 need data.own_rest (data/positions_dataset.py)")
        err, err_vel = own_rest_direction_error(pred_rot6d, target_pos, batch, weight_cfg.get("dir_scale_cm", 10.0))
        mask = own_rest_joint_mask(batch)
        for key, value in (("own_rest", err), ("own_rest_vel", err_vel)):
            if weight_cfg.get(f"{key}_wt", 0.0) > 0:
                loss_dict[f"loss_{key}"] = masked_loss(value, torch.zeros_like(value), mask, nn.L1Loss(reduction='none'))
                total_loss = total_loss + weight_cfg[f"{key}_wt"] * loss_dict[f"loss_{key}"]

    loss_dict["total_loss"] = total_loss
    return total_loss, loss_dict


def compute_joint_total_loss(
    model_out: Dict[str, Any],
    batch: Dict[str, Any],
    weight_cfg: Dict[str, float],
    pose_criterion,
    pose_vel_criterion,
    rot_criterion,
    vel_criterion,
    acc_criterion,
):
    pose_total, pose_loss_dict = compute_pose_losses(
        model_out=model_out,
        batch=batch,
        weight_cfg=weight_cfg,
        pose_criterion=pose_criterion,
        pose_vel_criterion=pose_vel_criterion,
    )

    rot_total, rot_loss_dict = compute_rot_loss(
        model_out=model_out,
        batch=batch,
        weight_cfg=weight_cfg,
        rot_criterion=rot_criterion,
        vel_criterion=vel_criterion,
        acc_criterion=acc_criterion,
    )

    total_loss = pose_total + rot_total

    loss_dict = {}
    loss_dict.update(pose_loss_dict)
    loss_dict.update(rot_loss_dict)
    loss_dict["total_loss"] = total_loss
    return total_loss, loss_dict