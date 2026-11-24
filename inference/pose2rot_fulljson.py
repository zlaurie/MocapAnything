### pose2rot_fulljson.py ###
# Test run of pose2rot_json.py on a full positions json: every gap-free run of the track, with the
# position error of the skeleton rebuilt from the predicted rotations pooled over all runs
# (mean, quartiles, per joint) and written to <save_dir>/metrics.json.
# Run a pose2rot model on whole clips: joint positions -> predicted joint rotations.
# Loads either a standalone pose2rot checkpoint or the pos2rot half of the released
# video2pose2rot checkpoint.
#   data.source: json → positions-only tracking export (see data/positions_json.py): no GT
#                       rotations, so no metrics; writes the predicted BVH and a video of the
#                       skeleton rebuilt from the predicted rotations (over the input positions).
import json
import os
import time
import numpy as np
import torch

from utils import bvh as BVH
from utils.logger import logger
from utils.config_utils import load_yaml_config, instantiate_from_config
from utils.rotation import rot6d_to_fk_positions
from utils.transforms3d import rotation_6d_to_matrix, matrix_to_euler_angles
from utils.visualization import plot_pose_compare_from_npy
from data.loader_v2 import collate_anyspecies_padded
from data.positions_json import load_positions_json, build_sample, make_embedder, load_rig, to_rig_rotations

TIME_KEYS = ("position", "rot6d_a", "image_embed")   # batch fields with a time axis (dim 1)


def receptive_margin(model_params):
    """Frames each output frame depends on, per side: every temporal attention layer sees
    ±temporal_window frames, and there is one per pose-encoder layer and per decoder block.
    Everything else in the model is per-frame, and temporal positions are relative (RoPE +
    delta-t bias), so a chunk padded by this margin reproduces the full-clip output exactly."""
    return model_params.get("temporal_window", 2) * (
        model_params.get("pose_layers", 4) + model_params.get("decoder_layers", 8)
    )


def forward_chunked(model, batch, chunk_size, margin):
    """Run pose2rot over a long clip in overlapping time chunks; returns pred_rot6d [B,T,J,6]."""
    T = batch["position"].shape[1]
    if not chunk_size or T <= chunk_size:
        return model(batch)["pred_rot6d"]

    preds = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        lo, hi = max(0, start - margin), min(T, end + margin)
        sub = {k: (v[:, lo:hi] if k in TIME_KEYS else v) for k, v in batch.items()}
        preds.append(model(sub)["pred_rot6d"][:, start - lo:end - lo])
    return torch.cat(preds, dim=1)


def load_pose2rot_state_dict(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt
    for key in ("model", "model_state", "state_dict"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    # released video2pose2rot checkpoint: keep only the pos2rot submodule
    if any(k.startswith("pos2rot.") for k in sd):
        sd = {k[len("pos2rot."):]: v for k, v in sd.items() if k.startswith("pos2rot.")}
    # DDP-saved checkpoints
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    return sd


def save_rotations_bvh(path, rot6d, offsets, parents, names, frametime, root_traj):
    """rot6d [T,J,6] local rotations (dataset row convention), offsets [J,3], root_traj [T,3]."""
    rot = torch.from_numpy(np.asarray(rot6d, dtype=np.float64))
    euler = np.degrees(matrix_to_euler_angles(rotation_6d_to_matrix(rot), "ZYX").numpy())
    positions = np.tile(offsets[None], (len(rot6d), 1, 1))
    positions[:, 0] += root_traj
    BVH.save_dict(path, {
        "rotations": euler, "positions": positions, "offsets": offsets, "parents": parents,
        "names": names, "order": "zyx", "frametime": frametime,
    }, fps=1.0 / frametime)


def save_rig_bvh(path, pred, clip, offsets, rig):
    """Predicted rotations on the target rig (data.rig_bvh), root path scaled from the data's body
    size to the rig's (ratio of the lengths of the bones both skeletons have), floor at y = 0."""
    pos = [rig["map"].get(jid, (None, None))[1] for jid in clip["ids"]]
    data_len = rig_len = 0.0
    for j, p in enumerate(clip["parents"]):
        if p >= 0 and pos[j] and pos[p]:
            data_len += np.linalg.norm(offsets[j])
            rig_len += np.linalg.norm(rig["rest"][rig["idx"][pos[j]]] - rig["rest"][rig["idx"][pos[p]]])
    floor = np.percentile(clip["positions"][..., 1].min(axis=1), 5)   # lowest joint, robust to glitches
    root = (clip["positions"][:, 0] - [0.0, floor, 0.0]) * (rig_len / data_len)
    traj = root - np.array([root[0, 0], 0.0, root[0, 2]])   # start at the origin, keep height
    save_rotations_bvh(path, to_rig_rotations(pred, clip, rig), rig["offsets"], rig["parents"], rig["names"],
                       clip["frametime"], traj - rig["offsets"][0])


def sync(device):
    if device.type == "cuda":   # CUDA runs asynchronously: wait for it before reading the clock
        torch.cuda.synchronize()


def get_model(cfg, device):
    model = instantiate_from_config(cfg["model"])
    missing, unexpected = model.load_state_dict(load_pose2rot_state_dict(cfg["checkpoint"]), strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint does not match the model config — missing={missing[:5]}... "
            f"unexpected={unexpected[:5]}... (check model.params, e.g. decoder_layers)"
        )
    model.to(device).eval()
    logger.info(f"Loaded pose2rot weights: {cfg['checkpoint']}")
    return model


def main(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = cfg["data"]
    chunk_size = data_cfg.get("chunk_size", 128)
    margin = data_cfg.get("chunk_margin") or receptive_margin(cfg["model"].get("params", {}))
    assert data_cfg.get("source") == "json"

    logger.info(f"chunk_size={chunk_size}, margin={margin} frames per side")

    out_cfg = cfg["output"]
    save_dir = out_cfg["save_dir"]

    model = get_model(cfg, device)

    rig = load_rig(data_cfg)
    clips = load_positions_json(data_cfg, rig)
    if not clips:
        raise RuntimeError("no clip long enough in the json — check data.track / data.min_frames")
    embed = make_embedder(data_cfg)

    errs, per_clip = [], []   # per-frame per-joint errors (cm, root excluded), pooled over all clips
    t_model = t_total = 0.0   # seconds over all clips: model forward only / whole per-clip loop body

    # inference
    with torch.no_grad():
        for clip in clips:
            t0 = time.perf_counter()
            sample, offsets = build_sample(clip, data_cfg, embed)
            batch = collate_anyspecies_padded([sample])
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            J, T = sample["J"], sample["F"]
            sync(device)
            t1 = time.perf_counter()
            pred = forward_chunked(model, batch, chunk_size, margin)[0, :, :J].float().cpu()
            sync(device)
            t_model += time.perf_counter() - t1

            clip_dir = os.path.join(save_dir, clip["rel"])
            os.makedirs(clip_dir, exist_ok=True)
            np.save(os.path.join(clip_dir, "pred_rot6d.npy"), pred.numpy())

            # skeleton rebuilt from the predicted rotations (meters, root-relative) vs the input
            par = torch.from_numpy(clip["parents"])
            fk = rot6d_to_fk_positions(pred[None], torch.from_numpy(offsets).float()[None], par[None],
                                       torch.ones(1))[0].numpy()
            inp = (clip["positions"] - clip["positions"][:, :1]).astype(np.float32)
            np.save(os.path.join(clip_dir, "pred_positions.npy"), fk)
            np.save(os.path.join(clip_dir, "input_positions.npy"), inp)
            err = np.linalg.norm(fk - inp, axis=-1)[:, 1:] * 100   # root is 0 by construction
            errs.append(err)
            per_clip.append({"clip": clip["rel"], "frames": T, "mean_cm": float(err.mean()),
                             "median_cm": float(np.median(err)), "max_cm": float(err.max())})
            logger.info(
                f"[{clip['rel']}] frames={T} joints={J} — no GT rotations, no metrics. "
                f"Skeleton rebuilt from predicted rotations vs input positions: "
                f"mean {err.mean():.1f} cm, max {err.max():.1f} cm"
            )

            if out_cfg.get("export_bvh", True) or out_cfg.get("export_video", True):
                root = clip["positions"][:, 0]
                traj = root - np.array([root[0, 0], 0.0, root[0, 2]])  # start at the origin, keep height
                save_rotations_bvh(os.path.join(clip_dir, "pred.bvh"), pred.numpy(), offsets,
                                   clip["parents"], clip["names"], clip["frametime"], traj)
                if rig is not None:
                    save_rig_bvh(os.path.join(clip_dir, "pred_rig.bvh"), pred.numpy(), clip, offsets, rig)

            if out_cfg.get("export_video", True):
                # blue: skeleton from predicted rotations; red: input positions (video_mode: compare)
                plot_pose_compare_from_npy(
                    pred_npy_path=os.path.join(clip_dir, "pred_positions.npy"),
                    gt_npy_path=os.path.join(clip_dir, "input_positions.npy"),
                    species_name=sample["species"],
                    save_dir=clip_dir,
                    fps=round(1.0 / clip["frametime"]),
                    wild_flag=out_cfg.get("video_mode", "compare") == "prediction",
                    bvh_roots=[save_dir],
                )
            t_total += time.perf_counter() - t0
    summary = summarize_errors(errs, per_clip, clips[0]["names"])
    n = summary["frames"]
    summary["time_per_frame_ms"] = {"model": 1000 * t_model / n, "total": 1000 * t_total / n}
    logger.info(f"time per valid frame ({n} frames, {device.type}): model {1000 * t_model / n:.3f} ms | "
                f"total {1000 * t_total / n:.3f} ms (input building, model, FK, outputs written)")
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Outputs written to {save_dir}")


JOINT_GROUPS = {"hands": ("RightHand", "LeftHand"), "feet": ("RightFoot", "LeftFoot"), "knees": ("RightLeg", "LeftLeg")}


def summarize_errors(errs, per_clip, names):
    """Position error of the skeleton rebuilt from the predicted rotations vs the input, pooled
    over every (frame, joint) of every clip; also per joint group (each stat computed per joint, then
    averaged over left and right) and per clip."""
    allerr = np.concatenate([e.reshape(-1) for e in errs])
    q = np.percentile(allerr, [25, 50, 75])
    overall = {"mean_cm": float(allerr.mean()), "q25_cm": float(q[0]), "median_cm": float(q[1]),
               "q75_cm": float(q[2]), "max_cm": float(allerr.max())}
    per_frame = np.concatenate([e.mean(axis=1) for e in errs])   # mean over joints, per frame
    joint = np.concatenate(errs, axis=0)
    col = {n: i for i, n in enumerate(names[1:])}
    per_joint = {}
    for g, js in JOINT_GROUPS.items():
        e = joint[:, [col[n] for n in js if n in col]]
        if e.size:
            jq = np.percentile(e, [25, 50, 75], axis=0)
            per_joint[g] = {"mean_cm": float(e.mean(axis=0).mean()), "q25_cm": float(jq[0].mean()),
                            "median_cm": float(jq[1].mean()), "q75_cm": float(jq[2].mean()),
                            "max_cm": float(e.max(axis=0).mean())}

    logger.info(f"=== {len(errs)} clip(s), {len(per_frame)} frames, {len(allerr)} joint positions (root excluded) ===")
    logger.info("all joints:  mean {mean_cm:.2f} | q25 {q25_cm:.2f} | median {median_cm:.2f} | q75 {q75_cm:.2f} | "
                "max {max_cm:.2f} cm".format(**overall))
    fq = np.percentile(per_frame, [25, 50, 75])
    logger.info(f"per frame (mean over joints): mean {per_frame.mean():.2f} | q25 {fq[0]:.2f} | "
                f"median {fq[1]:.2f} | q75 {fq[2]:.2f} | max {per_frame.max():.2f} cm")
    logger.info("per joint (mean of left and right):")
    for g, v in per_joint.items():
        logger.info(f"  {g:<6} mean {v['mean_cm']:6.2f} | q25 {v['q25_cm']:6.2f} | median {v['median_cm']:6.2f} | "
                    f"q75 {v['q75_cm']:6.2f} | max {v['max_cm']:6.2f} cm")
    return {"clips": len(errs), "frames": int(len(per_frame)), "overall": overall,
            "per_frame_mean_cm": {"mean": float(per_frame.mean()), "q25": float(fq[0]), "median": float(fq[1]),
                                  "q75": float(fq[2]), "max": float(per_frame.max())},
            "per_joint_mean_cm": per_joint, "per_clip": per_clip}



if __name__ == "__main__":
    main(load_yaml_config("configs/inference/inference_pose2rot_full_json.yaml"))
