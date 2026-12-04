# data.spine_target = "ik_fit": the training targets fitted offline (datalab-skeleton's FINETUNE.md
# "Spine bone lengths vs the curved target"). Per clip, its fixed-length skeleton (build_sample's:
# the clip's bone lengths, clip_lengths, on the rig's rest directions) posed by weighted least
# squares to the clip's positions (the model input: reshaped with data.reshape), root-relative
# (y-up, the mid hip at 0, as the loss); the fitted joint positions are the loss's target_position.
# Every target bone then has the skeleton's length (reachable), and the error goes where the
# weights put it. The terms:
#   - positions (cm): every joint; the neck's error along the mid hip -> neck line at NECK_ALONG of
#     its weight (the tracker's torso length is off on leans, its direction isn't); the joints of
#     RELATIVE by their offset from their anchor: the head, face, shoulders and collarbones from the
#     neck, the elbows from their shoulder, so they move with the neck when it takes the torso's
#     length back (matched in place, the neck got ahead of the shoulders, held back by the arms,
#     and the head bone tipped back to reach a head left behind); the wrists stay matched in place;
#   - spine prior (with the spine joints): each spine bone's direction vs spine_curved's (the lean
#     table), x10 cm;
#   - smoothness: the joints' acceleration over the clip's frames (cm per frame^2), SMOOTH divided by
#     data.frame_stride^4: per kept frame the same motion has stride^2 the acceleration, so the
#     weight set at stride 1 (the prototype) keeps its balance with the positions (undivided, the
#     term cut across the fast hands' arc at stride 2).
# Adam from the direction-matching solve (solve_frame_rotations), all the clips of a batch at once.
# Run once (train/fit_targets.py, one cache file per track and split, cache_file); the dataset
# reads the caches (positions_dataset.py), never fits. datalab-skeleton's pose2pose.py (its
# processes/p_pose2rot_pre/ikfit.py) is the same fit, to look at it in the viewer.
import hashlib
import json
import os

import numpy as np
import torch

from data.positions_json import SPINE_IDS, _spine_rest, clip_lengths, solve_frame_rotations, spine_curved
from utils.transforms3d import rotation_6d_to_matrix

NECK_ALONG = 0.1     # weight of the neck's error along the torso line
# joint: anchor, the joint's error measured from its anchor's (the anchor's own error, not its offset)
RELATIVE = {**{jid: "1" for jid in ("35", "0", "15", "16", "17", "18", "2", "5", "29", "30")}, "3": "2", "6": "5"}
SPINE_PRIOR = 1.0    # weight of the spine directions' term (x10 cm)
SMOOTH = 1.0         # weight of the acceleration term at frame stride 1 (divided by the stride^4)
STEPS, LR = 600, 0.01
MAX_ROWS = 60000     # frames per batch (GPU memory)
FIT_SETTINGS = {"neck_along": NECK_ALONG, "relative": RELATIVE, "spine_prior": SPINE_PRIOR, "smooth": SMOOTH, "smooth_per_stride": "stride^-4", "steps": STEPS, "lr": LR}
# the data settings that change the clips or their skeletons (the cache is only valid for them)
DATA_KEYS = ("layout", "joint_ids", "up_axis", "min_frames", "frame_stride", "drop_bad_frames", "rig_bvh", "rig_map",
             "reshape", "length_upright_deg", "test_fraction")


def cache_file(npz_path, split, cfg):
    """The cache of a track's split: <track folder>/ik_fit/<track>_<split>_<hash>.npz, the hash over
    FIT_SETTINGS and the data settings DATA_KEYS."""
    settings = {"fit": FIT_SETTINGS, "data": {key: cfg.get(key) for key in DATA_KEYS}}
    digest = hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:10]
    name = os.path.splitext(os.path.basename(npz_path))[0]
    return os.path.join(os.path.dirname(npz_path), "ik_fit", f"{name}_{split}_{digest}.npz")


def load_cache(npz_path, split, cfg):
    """{clip rel: fitted positions [T,J,3] (y-up, the clip's positions' axes and root)} of a track's split."""
    path = cache_file(npz_path, split, cfg)
    if not os.path.exists(path):
        raise RuntimeError(f"data.spine_target = 'ik_fit': no fitted targets for {npz_path} ({split}), "
                           f"expected {path}: run train/fit_targets.py with this config first")
    with np.load(path) as stored:
        return {rel: stored[rel] for rel in stored.files}


class _Skeleton:
    """The batched forward kinematics of one layout (parents [J]): the global rotations by pointer
    doubling (each round: a joint's product times its current ancestor's, the ancestor's ancestor
    next; index J is the identity, its own ancestor), the positions as each joint's sum of its
    path's bones."""

    def __init__(self, parents, device):
        J = len(parents)
        depth = [0] * J
        for j, p in enumerate(parents):
            depth[j] = 0 if p < 0 else depth[p] + 1
        self.rounds = int(np.ceil(np.log2(max(depth) + 1)))
        self.ancestor = torch.as_tensor([J if p < 0 else p for p in parents] + [J], device=device)
        self.parent_or_identity = torch.as_tensor([J if p < 0 else p for p in parents], device=device)
        path = np.zeros((J, J), dtype=np.float32)   # [i, a]: bone a (parent -> a) is on the root -> i path
        for i in range(J):
            a = i
            while parents[a] >= 0:
                path[i, a] = 1.0
                a = parents[a]
        self.path = torch.as_tensor(path, device=device)

    def positions(self, local, offsets):
        """local [N,J,3,3], offsets [N,J,3] -> positions [N,J,3] (root at 0)."""
        N = local.shape[0]
        identity = torch.eye(3, dtype=local.dtype, device=local.device).expand(N, 1, 3, 3)
        glob, ancestor = torch.cat([local, identity], 1), self.ancestor
        for _ in range(self.rounds):
            glob = torch.cat([glob[:, ancestor[:-1]] @ glob[:, :-1], identity], 1)
            ancestor = ancestor[ancestor]
        bones = (glob[:, self.parent_or_identity] @ offsets[..., None])[..., 0]
        return torch.einsum("ia,nac->nic", self.path, bones)


def _fit_batch(clips, cfg, device):
    """The clips (one layout) fitted together -> [fitted [T,J,3] per clip] (y-up, the clip's root)."""
    ids, parents = clips[0]["ids"], [int(p) for p in clips[0]["parents"]]
    at = {jid: k for k, jid in enumerate(ids)}
    spine = all(j in at for j in (*SPINE_IDS, "1", "9", "12"))
    skeleton = _Skeleton(parents, device)

    # step 1: per clip, the skeleton's offsets (rest directions x the clip's lengths), the root-relative
    # positions, the start (direction matching per frame), the spine prior, the smoothness triples
    rels, offsets, init, priors, triples, start = [], [], [], [], [], 0
    for clip in clips:
        P = clip["positions"]
        lengths = clip_lengths(P, parents, ids, cfg)
        directions = np.array([[0.0, 0.0, 0.0]] + [np.asarray(d, dtype=np.float64) / np.linalg.norm(d) for d in clip["rest_dirs"][1:]])
        clip_offsets = directions * lengths[:, None]
        rel = P - P[:, :1]
        rels.append(rel)
        offsets.append(np.broadcast_to(clip_offsets, rel.shape))
        init += [solve_frame_rotations(clip_offsets, parents, frame, clip.get("fold")) for frame in rel]
        if spine:
            curved = spine_curved(P[:, 0], P[:, at["1"]], P[:, at["9"]], P[:, at["12"]], _spine_rest(clip["layout"]))
            chain = [P[:, 0], *curved, P[:, at["1"]]]
            bones = np.stack([b - a for a, b in zip(chain[:-1], chain[1:])], 1)
            priors.append(bones / np.linalg.norm(bones, axis=-1, keepdims=True))
        triples += [(start + t - 2, start + t - 1, start + t) for t in range(2, len(P))]
        start += len(P)

    # step 2: the tensors
    tensor = lambda arrays: torch.as_tensor(np.concatenate(arrays) if isinstance(arrays, list) else arrays, dtype=torch.float32, device=device)
    rot6d = torch.nn.Parameter(tensor(np.stack(init)))
    target, offsets = tensor(rels), tensor(offsets)
    prior = tensor(priors) if spine else None
    spine_children = [at[j] for j in (*SPINE_IDS, "1")] if spine else []
    triples = torch.as_tensor(triples, dtype=torch.long, device=device) if triples else None
    neck = at["1"]
    relative = torch.zeros(len(ids), 1, device=device)   # 1 on the joints whose error is measured from their anchor
    anchor = torch.arange(len(ids), device=device)
    for jid, anchor_id in RELATIVE.items():
        if jid in at and anchor_id in at:
            relative[at[jid]], anchor[at[jid]] = 1.0, at[anchor_id]
    torso_dir = target[:, neck] / target[:, neck].norm(dim=-1, keepdim=True)
    smooth = SMOOTH / cfg.get("frame_stride", 1) ** 4
    optimiser = torch.optim.Adam([rot6d], lr=LR)

    # step 3: the fit
    for _ in range(STEPS):
        pos = skeleton.positions(rotation_6d_to_matrix(rot6d), offsets)
        error = 100 * (pos - target)
        error = error - relative * error[:, anchor]
        along = (error[:, neck] * torso_dir).sum(-1, keepdim=True) * torso_dir
        error = torch.cat([error[:, :neck], (error[:, neck] - along + NECK_ALONG ** 0.5 * along)[:, None], error[:, neck + 1:]], 1)
        loss = error.pow(2).sum(-1).mean()
        if spine:
            bones = torch.stack([pos[:, c] - pos[:, parents[c]] for c in spine_children], 1)
            loss = loss + SPINE_PRIOR * (10 * (bones / bones.norm(dim=-1, keepdim=True) - prior)).pow(2).sum(-1).mean()
        if triples is not None:
            accel = 100 * (pos[triples[:, 2]] - 2 * pos[triples[:, 1]] + pos[triples[:, 0]])
            loss = loss + smooth * accel.pow(2).sum(-1).mean() * len(triples) / len(pos)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

    # step 4: back per clip, on the clip's root
    with torch.no_grad():
        fitted = skeleton.positions(rotation_6d_to_matrix(rot6d), offsets).cpu().numpy().astype(np.float64)
    out, start = [], 0
    for clip in clips:
        n = len(clip["positions"])
        out.append(fitted[start:start + n] + clip["positions"][:, :1])
        start += n
    return out


def fit_clips(clips, cfg, device="cuda"):
    """{clip rel: fitted positions [T,J,3]} (y-up, the clip's root): the clips in batches of up to
    MAX_ROWS frames, grouped by layout (the kept joints)."""
    out, groups = {}, {}
    for clip in clips:
        groups.setdefault(tuple(clip["ids"]), []).append(clip)
    for group in groups.values():
        batch, rows = [], 0
        for clip in group + [None]:
            if clip is None or (batch and rows + len(clip["positions"]) > MAX_ROWS):
                if batch:
                    out.update(zip([c["rel"] for c in batch], _fit_batch(batch, cfg, device)))
                batch, rows = [], 0
            if clip is not None:
                batch.append(clip)
                rows += len(clip["positions"])
    return out
