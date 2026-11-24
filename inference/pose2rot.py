### pose2rot.py ###
# Run a pose2rot model on whole clips: joint positions -> predicted joint rotations.
# Loads either a standalone pose2rot checkpoint or the pos2rot half of the released
# video2pose2rot checkpoint.
#   data.source: npz  → dataset clips (bvh/ + bvh_pose/) with GT rotations: per-clip metrics,
#                       pred/gt BVH and a pred-vs-gt skeleton video.
#   data.source: json → positions-only tracking export (see data/positions_json.py): no GT
#                       rotations, so no metrics; writes the predicted BVH and a video of the
#                       skeleton rebuilt from the predicted rotations (over the input positions).
import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from utils import bvh as BVH
from utils.logger import logger
from utils.config_utils import load_yaml_config, instantiate_from_config
from utils.npy2bvh import convert_npy_to_bvh
from utils.rotation import rot6d_to_fk_positions
from utils.transforms3d import rotation_6d_to_matrix, matrix_to_euler_angles
from utils.visualization import plot_bvh_compare, plot_pose_compare_from_npy
from data.loader_v2 import AnySpeciesPoseDataset, collate_anyspecies_padded
from train.pose2rot import evaluate_batch_metrics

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


def run_json(model, cfg, device, chunk_size, margin):
    from data.positions_json import load_positions_json, build_sample, make_embedder

    data_cfg, out_cfg = cfg["data"], cfg["output"]
    save_dir = out_cfg["save_dir"]
    clips = load_positions_json(data_cfg)
    if not clips:
        raise RuntimeError("no clip long enough in the json — check data.track / data.min_frames")
    embed = make_embedder(data_cfg)

    with torch.no_grad():
        for clip in clips:
            sample, offsets = build_sample(clip, data_cfg, embed)
            batch = collate_anyspecies_padded([sample])
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            J, T = sample["J"], sample["F"]
            pred = forward_chunked(model, batch, chunk_size, margin)[0, :, :J].float().cpu()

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
            err = np.linalg.norm(fk - inp, axis=-1) * 100
            logger.info(
                f"[{clip['rel']}] frames={T} joints={J} — no GT rotations, no metrics. "
                f"Skeleton rebuilt from predicted rotations vs input positions: "
                f"mean {err.mean():.1f} cm, max {err.max():.1f} cm"
            )

            if out_cfg.get("export_bvh", True) or out_cfg.get("export_video", True):
                root = clip["positions"][:, 0]
                traj = root - np.array([root[0, 0], 0.0, root[0, 2]])   # start at the origin, keep height
                save_rotations_bvh(os.path.join(clip_dir, "pred.bvh"), pred.numpy(), offsets,
                                   clip["parents"], clip["names"], clip["frametime"], traj)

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
    logger.info(f"Outputs written to {save_dir}")


def main(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    out_cfg = cfg["output"]

    model = instantiate_from_config(cfg["model"])
    missing, unexpected = model.load_state_dict(load_pose2rot_state_dict(cfg["checkpoint"]), strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint does not match the model config — missing={missing[:5]}... "
            f"unexpected={unexpected[:5]}... (check model.params, e.g. decoder_layers)"
        )
    model.to(device).eval()
    logger.info(f"Loaded pose2rot weights: {cfg['checkpoint']}")

    chunk_size = data_cfg.get("chunk_size", 128)
    margin = data_cfg.get("chunk_margin") or receptive_margin(cfg["model"].get("params", {}))
    logger.info(f"chunk_size={chunk_size}, margin={margin} frames per side")
    if data_cfg.get("source", "npz") == "json":
        return run_json(model, cfg, device, chunk_size, margin)

    species_filter = [data_cfg["species"]] if data_cfg.get("species") else data_cfg.get("limit_species_debug", [])
    dataset = AnySpeciesPoseDataset(
        bvh_dir=data_cfg["bvh_dir"],
        window=data_cfg.get("min_frames", 16),   # clips shorter than this are skipped
        mmap=True,
        cache_scale=True,
        limit_species_debug=species_filter,
        split_json=data_cfg.get("split_json"),
        split_mode="test" if data_cfg.get("split_json") else None,   # no split → every clip
        split_group=data_cfg.get("split_group"),
        memory_pkl_path=data_cfg.get("memory_pkl_path"),
        preload_all=False,
        use_image=False,
    )
    dataset.window = 10 ** 9   # test mode takes frames [0, min(window, F)) → the whole clip
    if len(dataset) == 0:
        raise RuntimeError("no test clips found — check data.species / data.split_json / data.limit_species_debug")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_anyspecies_padded)

    save_dir = out_cfg["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    metric_sums, n = {}, 0

    with torch.no_grad():
        for it, batch in zip(dataset.items, loader):
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            model_out = {"pred_rot6d": forward_chunked(model, batch, chunk_size, margin)}
            metrics = {k: float(v) for k, v in evaluate_batch_metrics(model_out, batch).items()}
            for k, v in metrics.items():
                metric_sums[k] = metric_sums.get(k, 0.0) + v
            n += 1

            name = it["rel"].replace("/", "_")
            species = batch["species"][0]
            logger.info(
                f"[{name}] frames={batch['rot6d_a'].shape[1]} "
                f"angle_l1={metrics['angle_l1']:.2f} deg, root_angle_l1={metrics['root_angle_l1']:.2f} deg, "
                f"fk_l1={metrics['fk_l1']:.4f}"
            )

            if out_cfg.get("export_bvh", True) or out_cfg.get("export_video", True):
                J = int(batch["J_valid"][0])
                bvh_paths = {}
                for tag, rot in (("pred", model_out["pred_rot6d"]), ("gt", batch["rot6d_a"])):
                    npy_path = os.path.join(save_dir, f"{name}_{tag}.npy")
                    np.save(npy_path, rot[0, :, :J].detach().cpu().numpy())
                    bvh_paths[tag] = convert_npy_to_bvh(npy_path, data_cfg["character_base_dir"], species)

                if out_cfg.get("export_video", True):
                    # skeleton overlay: Pred (blue) vs GT (red), front + side views
                    plot_bvh_compare(
                        pred_bvh_path=bvh_paths["pred"],
                        gt_bvh_path=bvh_paths["gt"],
                        species_name=species,
                        species_actual=name.split("#", 1)[-1],
                        save_dir=save_dir,
                        fps=out_cfg.get("fps", 30),
                    )

    logger.info(
        f"[Mean over {n} clips] "
        + ", ".join(f"{k}={v / n:.4f}" for k, v in metric_sums.items())
    )
    logger.info(f"Outputs written to {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate pose2rot on GT joint positions")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    args = parser.parse_args()
    main(load_yaml_config(args.config))
