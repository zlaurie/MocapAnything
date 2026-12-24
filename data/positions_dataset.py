# Training windows from positions-only tracking data (npz per track, preprocess/malt_to_positions.py),
# for position-only fine-tuning of pose2rot (train/pose2rot.py with data.source: positions).
#
# Clips, rig and normalization are those of inference on a positions JSON (data/positions_json.py):
# gap-free runs of a track, a neutral T-pose rig with the track's bone lengths, positions / max|pos|.
# The reference frame's rotations are solved from its positions (solve_frame_rotations); there are
# no ground-truth rotations, so rot6d_a is a placeholder and only position losses can be used.
# Train: random windows, reference frame anywhere in the clip (as the zoo loader), random yaw.
# Test: fixed windows, reference = first frame of the clip (as inference).
# target_position: what the loss compares the FK with (data.spine_target = "curved": the positions
# with a curved spine, positions_json.track_clips; "ik_fit": the targets fitted offline, read from
# their cache, data/ik_fit.py; else the positions), cut and turned with them.
# Split: the last data.test_fraction of each track's time span is the test set.
# dir_joint_mask [J]: the joints whose bone from their parent is in data.dir_bones ("parent-child"
# json ids), for the loss's bone-direction term (utils/loss.compute_position_loss, dir_wt);
# spine_joint_mask [J]: the spine chain's bones (SPINE_BONES), for the test metric spine_deg.
# own_rest_dir [J,3] (data.own_rest, option C): the bones' unit rest directions on the tracking's
# T-pose (positions_json.tracking_rest_dirs), for the loss's own_rest terms; not turned by the yaw
# augmentation (rest-pose directions, the model's rotations carry the facing).
# data.lean_weight (train, random windows only): windows whose hips -> neck lean (deg from vertical,
# max over the window) goes far forward drawn more often: weight 1 below from_deg, max_weight from
# to_deg on, linear between; null: every window start alike.
import glob
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from data.ik_fit import load_cache
from data.loader_v2 import collate_anyspecies_padded
from data.positions_json import (build_sample, get_layout, load_rig, make_embedder, solve_frame_rotations, track_clips,
                                 tracking_rest_dirs)
from utils.logger import logger


SPINE_BONES = ("8-31", "31-32", "32-33", "33-1")
LEAN_ENDS = ("8", "1")   # mid hip, neck


def split_frames(ts, split_mode, test_fraction):
    """[N] bool: a track's frames (ts [N] ms) in the split, the last test_fraction of its time span
    the test set (train/fit_targets.py cuts the same)."""
    cut = ts[0] + (1.0 - test_fraction) * (ts[-1] - ts[0])
    return ts < cut if split_mode == "train" else ts >= cut


def _bone_mask(ids, parents, bones):
    """[J] bool: joint k is the child of one of these "parent-child" bones (with that parent kept)."""
    bones = set(bones)
    return np.array([p >= 0 and f"{ids[p]}-{jid}" in bones for jid, p in zip(ids, parents)], dtype=np.bool_)


def _window_leans(position, ids, window):
    """[F - window + 1] max hips -> neck angle from vertical (deg) over each window (y-up)."""
    hips, neck = (ids.index(j) for j in LEAN_ENDS)
    torso = position[:, neck] - position[:, hips]
    lean = np.degrees(np.arccos(np.clip(torso[:, 1] / np.maximum(np.linalg.norm(torso, axis=-1), 1e-9), -1, 1)))
    return np.lib.stride_tricks.sliding_window_view(lean, window).max(axis=-1)


def _yaw(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=np.float32)


class PositionsWindowDataset(Dataset):
    def __init__(self, cfg, split_mode, window):
        self.split_mode = split_mode
        self.window = window
        self.augment_yaw = split_mode == "train" and cfg.get("augment_yaw", True)
        test_fraction = cfg.get("test_fraction", 0.1)

        patterns = cfg["positions_glob"]
        patterns = [patterns] if isinstance(patterns, str) else patterns
        files = sorted({f for p in patterns for f in glob.glob(p)})
        if not files:
            raise RuntimeError(f"no npz matches data.positions_glob={patterns}")

        layout = get_layout(cfg, load_rig(cfg))
        embedder, t5_cache = make_embedder(cfg), {}

        def embed(names):   # same joint names for every clip: encode once
            key = tuple(names)
            if key not in t5_cache:
                t5_cache[key] = embedder(names)
            return t5_cache[key]

        self.clips = []
        for path in files:
            d = np.load(path)
            ts, ids, P = d["ts"], [str(i) for i in d["joint_ids"]], d["positions"]
            sel = split_frames(ts, split_mode, test_fraction)
            if sel.sum() < 2:
                continue
            tag = os.path.splitext(os.path.basename(path))[0] + "_"
            fitted = load_cache(path, split_mode, cfg) if cfg.get("spine_target") == "ik_fit" else None
            racket = d["racket"][sel] if "racket" in d else None   # data.hand_on_racket
            for clip in track_clips(ts[sel], ids, P[sel], cfg, layout, tag=tag, racket=racket):   # applies data.frame_stride
                if len(clip["positions"]) < window:
                    continue
                if fitted is not None:   # data.spine_target = "ik_fit": the targets fitted offline (train/fit_targets.py)
                    if clip["rel"] not in fitted:
                        raise RuntimeError(f"{clip['rel']}: not in the fitted targets' cache of {path} ({split_mode}): run train/fit_targets.py again")
                    clip["targets"] = fitted[clip["rel"]]
                sample, offsets = build_sample(clip, {**cfg, "ref_frame": 0}, embed)
                for k in ("rot6d_a", "image_embed", "memory_pose", "memory_rot6d"):
                    sample.pop(k)
                pos_rel = clip["positions"] - clip["positions"][:, :1]
                sample["dir_joint_mask"] = _bone_mask(clip["ids"], clip["parents"], cfg.get("dir_bones") or ())
                sample["spine_joint_mask"] = _bone_mask(clip["ids"], clip["parents"], SPINE_BONES)
                if cfg.get("own_rest"):
                    sample["own_rest_dir"] = tracking_rest_dirs(clip, cfg)
                self.clips.append({
                    "base": sample, "offsets": offsets, "parents": clip["parents"], "fold": clip["fold"],
                    "pos_scale": np.float32(np.abs(pos_rel).max()),   # meters per unit of sample["position"]
                    "ids": clip["ids"],
                })
        del embedder
        if not self.clips:
            raise RuntimeError(f"no {split_mode} clip of >= {window} frames in {files}")

        # windows: (clip index, start), non-overlapping
        self.windows = [(c, s) for c, clip in enumerate(self.clips)
                        for s in range(0, clip["base"]["F"] - window + 1, window)]
        max_test = cfg.get("max_test_windows")
        if split_mode != "train" and max_test and len(self.windows) > max_test:
            keep = np.linspace(0, len(self.windows) - 1, max_test).round().astype(int)
            self.windows = [self.windows[i] for i in keep]
        # train: data.train_windows_per_epoch random windows per epoch (any start, uniform over all
        # possible windows) instead of every non-overlapping window; null → all of them
        self.per_epoch = cfg.get("train_windows_per_epoch") if split_mode == "train" else None
        self.n_starts = [clip["base"]["F"] - window + 1 for clip in self.clips]
        self.start_cum = None   # cumulative sampling weights over every (clip, start), data.lean_weight
        lean_cfg = cfg.get("lean_weight") if self.per_epoch else None
        if lean_cfg:
            if not all(j in self.clips[0]["ids"] for j in LEAN_ENDS):
                raise RuntimeError(f"data.lean_weight needs the joints {LEAN_ENDS}")
            leans = np.concatenate([_window_leans(c["base"]["position"], c["ids"], window) for c in self.clips])
            low, high, top = lean_cfg["from_deg"], lean_cfg["to_deg"], lean_cfg["max_weight"]
            weights = 1.0 + (top - 1.0) * np.clip((leans - low) / (high - low), 0.0, 1.0)
            self.start_cum = np.cumsum(weights)
            self.clip_first = np.cumsum([0] + self.n_starts[:-1])   # flat index of each clip's first start
            leaning = leans >= low
            logger.info(f"[positions {split_mode}] lean_weight {lean_cfg}: windows leaning >= {low} deg: "
                        f"{leaning.mean():.1%} of the starts, {weights[leaning].sum() / weights.sum():.1%} of the draws")
        frames = sum(c["base"]["F"] for c in self.clips)
        logger.info(f"[positions {split_mode}] {len(files)} file(s), {len(self.clips)} clip(s), {frames} frames "
                    f"(frame_stride {cfg.get('frame_stride', 1)}), {len(self.windows)} windows of {window}"
                    + (f", {self.per_epoch} random ones per epoch" if self.per_epoch else ""))

    def __len__(self):
        return self.per_epoch or len(self.windows)

    def __getitem__(self, idx):
        if self.per_epoch and self.start_cum is not None:
            flat = min(int(np.searchsorted(self.start_cum, random.random() * self.start_cum[-1], side="right")),
                       len(self.start_cum) - 1)
            c = int(np.searchsorted(self.clip_first, flat, side="right")) - 1
            s = flat - int(self.clip_first[c])
        elif self.per_epoch:
            c = random.choices(range(len(self.clips)), weights=self.n_starts)[0]
            s = random.randint(0, self.n_starts[c] - 1)
        else:
            c, s = self.windows[idx]
        clip = self.clips[c]
        base, W = clip["base"], self.window
        F = base["F"]
        if self.split_mode == "train":
            if not self.per_epoch:
                s = min(s + random.randint(0, W - 1), F - W)
            r = random.randint(0, F - 1)
        else:
            r = 0
        pos = base["position"][s:s + W]
        target = base.get("target_position", base["position"])[s:s + W]
        ref_pos = base["position"][r]
        if self.augment_yaw:   # root-relative positions, y-up: any rotation about y is a valid motion
            R = _yaw(random.uniform(-np.pi, np.pi))
            pos, target, ref_pos = pos @ R.T, target @ R.T, ref_pos @ R.T
        ref_rot = solve_frame_rotations(clip["offsets"], clip["parents"], ref_pos, clip["fold"])
        J = base["J"]
        return {
            **base,
            "rel": f"{base['rel']}@{s}", "F": W, "W": W,
            "position": np.ascontiguousarray(pos, dtype=np.float32), "ref_position": ref_pos.astype(np.float32),
            "target_position": np.ascontiguousarray(target, dtype=np.float32),
            "memory_pose": ref_pos[None].astype(np.float32), "memory_rot6d": ref_rot[None],
            "rot6d_a": np.broadcast_to(ref_rot, (W, J, 6)).copy(),   # placeholder, NOT ground truth
            "ref_rot6d_a": ref_rot,
            "image_embed": np.zeros((W, 1, 1), dtype=np.float32),
            "pos_scale": clip["pos_scale"],
        }


def collate_positions(batch):
    out = collate_anyspecies_padded(batch)
    out["pos_scale"] = torch.tensor([b["pos_scale"] for b in batch], dtype=torch.float32)
    # the loss's target, padded like the positions (joint axis)
    target = np.zeros(tuple(out["position"].shape), dtype=np.float32)
    for i, b in enumerate(batch):
        target[i, :, :b["J"]] = b["target_position"]
    out["target_position"] = torch.from_numpy(target)
    # the bone masks, padded like the joint mask
    J_max = out["joint_mask"].shape[1]
    for key in ("dir_joint_mask", "spine_joint_mask"):
        mask = np.zeros((len(batch), J_max), dtype=np.bool_)
        for i, b in enumerate(batch):
            mask[i, :b["J"]] = b[key][:J_max]
        out[key] = torch.from_numpy(mask)
    if "own_rest_dir" in batch[0]:   # data.own_rest: padded with zeros (masked by joint_mask)
        dirs = np.zeros((len(batch), J_max, 3), dtype=np.float32)
        for i, b in enumerate(batch):
            dirs[i, :b["J"]] = b["own_rest_dir"][:J_max]
        out["own_rest_dir"] = torch.from_numpy(dirs)
    return out
