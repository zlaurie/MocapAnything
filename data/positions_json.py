### positions_json.py ###
# Positions-only input for pose2rot: {timestamp_ms: {track_id: {joint_id: [x, y, z]}}}
# (e.g. a tracking export). Builds the same per-clip sample dict as
# AnySpeciesPoseDataset.__getitem__, so the model and collate_anyspecies_padded work unchanged.
#
# Such data has no rig and no rotations, but the model needs a rig (rest pose) and one
# reference frame with known rotations. Both are built here:
#   - rig: a neutral T-pose (per-bone rest directions of the layout) with the data's bone
#     lengths. The model was trained on T/A-pose rigs; using a frame of the motion as the rest
#     pose instead was measured to be ~3x worse.
#   - reference frame (ref_frame): its local rotations relative to that T-pose, solved from its
#     positions (Kabsch for joints with several children, minimal swing for one child). Only
#     this frame; all other frames are predicted by the model. Twist is not observable, so the
#     reference uses zero twist.
# rot6d_a is a placeholder (the reference rotations repeated), not ground truth — no rotation
# metrics can be computed from it.
import json
import os
import sys
from collections import deque

import numpy as np
import torch

from utils import bvh as BVH
from utils.logger import logger
from utils.transforms3d import rotation_6d_to_matrix
from data.loader_v2 import MAX_JOINTS

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from preprocess.build_species_info import auto_clean, create_topology_edge_relations, make_t5_encoder

# (json joint id, joint name, parent json id, T-pose direction of the bone from the parent),
# OpenPose BODY_25 ids + "35" (head center). Directions are Y-up, facing +Z, left = +X; body
# bones from a standard humanoid T-pose (Mixamo), face points from their mean position around
# the head center in tracking data, except the ears: straight out to the sides, since the head
# center is built as their midpoint (DERIVED_JOINTS; the tracked face has them there too, the
# measured head center doesn't). Order is depth-first (parents before children). Missing
# joints are dropped and their children re-attached to the nearest kept ancestor.
# Optional 5th field on a hinge joint (elbow, knee): the direction its child bone folds toward
# in the T-pose frame (forearm forward, shin backward). The reference frame's twist of the
# bone above (upper arm, thigh) is then chosen so the limb bends around that hinge instead of
# an arbitrary axis; measured on the soccer clip: hands 18.8 → 9.2 cm.
# 25-28 (tennis): two points rigidly fixed on each hand (wrist→25 9.0 cm, wrist→26 11.9 cm,
# 54° apart), 25/27 on the thumb side (in front of 26/28 when the arm hangs), in the plane of
# the forearm. With two children the hand's full rotation, twist included, is observable.
# Directions: hand axis = forearm (neutral wrist), palm down, thumb side forward.
# 31-33 (spine bones, the avatar's ids): not tracked, computed from the hips and the neck (SPINE_IDS,
# track_clips; datalab-skeleton's data.spine = "pre"). Dropped with joint_ids that lacks them (the
# neck then hangs from the hips, as before).
# 29 / 30 (collarbones, the avatar's ids LeftShoulder / RightShoulder): not tracked, computed from
# the neck, shoulders and mid hip (CLAVICLE_IDS, track_clips; datalab-skeleton's P2R_CLAVICLE =
# "model"); the shoulders hang from Spine2 through them, as in the avatar. Dropped with joint_ids
# that lacks them: the shoulders then hang from the neck (DROPPED_PARENT).
BODY25_LAYOUT = [
    ("8", "Hips", None, None),
    ("9", "RightUpLeg", "8", (-0.97, -0.15, 0.2)), ("10", "RightLeg", "9", (0, -1, 0), (0, 0, -1)),
    ("11", "RightFoot", "10", (0, -1, -0.1)), ("22", "RightToeBase", "11", (-0.2, -0.35, 0.9)),
    ("12", "LeftUpLeg", "8", (0.97, -0.15, 0.2)), ("13", "LeftLeg", "12", (0, -1, 0), (0, 0, -1)),
    ("14", "LeftFoot", "13", (0, -1, -0.1)), ("19", "LeftToeBase", "14", (0.2, -0.35, 0.9)),
    ("31", "Spine", "8", (0, 0.99, 0.12)), ("32", "Spine1", "31", (0, 1, 0.01)), ("33", "Spine2", "32", (0, 0.99, 0.16)),
    ("1", "Neck", "33", (0, 1, -0.05)),
    ("30", "RightShoulder", "33", (-0.46, 0.76, -0.45)),
    ("2", "RightArm", "30", (-0.97, 0.24, -0.04)), ("3", "RightForeArm", "2", (-1, 0, 0), (0, 0, 1)), ("4", "RightHand", "3", (-1, 0, 0)),
    ("27", "RightHandIndex1", "4", (-0.82, 0, 0.57)), ("28", "RightHandPinky1", "4", (-0.95, 0, -0.33)),
    ("29", "LeftShoulder", "33", (0.46, 0.76, -0.45)),
    ("5", "LeftArm", "29", (0.97, 0.24, -0.04)), ("6", "LeftForeArm", "5", (1, 0, 0), (0, 0, 1)), ("7", "LeftHand", "6", (1, 0, 0)),
    ("25", "LeftHandIndex1", "7", (0.82, 0, 0.57)), ("26", "LeftHandPinky1", "7", (0.95, 0, -0.33)),
    ("35", "Head", "1", (0, 0.98, 0.2)),
    ("0", "Nose", "35", (0, -0.14, 0.99)),
    ("15", "RightEye", "35", (-0.49, 0.12, 0.86)), ("16", "LeftEye", "35", (0.49, 0.12, 0.86)),
    ("17", "RightEar", "35", (-1, 0, 0)), ("18", "LeftEar", "35", (1, 0, 0)),
]
LAYOUTS = {"body25": BODY25_LAYOUT}

# Layout joints some exports lack, built from others when missing: json id -> ids averaged.
# Head center = ear midpoint (tennis has no 35; on the soccer clip, where both exist: 2.9 cm
# mean error). Without it the face points hang off the neck with head-center directions.
DERIVED_JOINTS = {"35": ("17", "18")}

# Spine joints, never tracked (datalab-skeleton's data.spine = "pre", its pre-GPU process
# processes/p_pose2rot_pre/spine.py computes the same input at inference):
#   - input: on the straight mid hip (8) -> neck (1) line, at the shares of the rig's rest bone
#     lengths Hips -> Spine -> Spine1 -> Spine2 -> Neck (positions only);
#   - target (data.spine_target = "curved", the loss only: track_clips "targets", build_sample
#     "target_position"): the rig's rest spine turned to the hips' facing (right -> left hips) and
#     bent bone by bone with SPINE_LEAN (forward lean of each bone from the observed hips -> neck
#     lean), then rotated and scaled about the mid hip so that it ends on the observed neck. The
#     model sees a straight back and learns to output a curved one. "straight" (default): the
#     target is the input. "ik_fit": every joint's target fitted offline on the clip's skeleton
#     (data/ik_fit.py, train/fit_targets.py; the dataset reads the cache).
# The rig's rest offsets are the layout's directions on the rig (_layout_on_rig: data.rig_bvh needed).
SPINE_IDS = ("31", "32", "33")
SPINE_SOURCES = ("8", "1")            # mid hip, neck
# Collarbone joints, never tracked (datalab-skeleton's P2R_CLAVICLE = "model"; its pre-GPU process
# processes/p_pose2rot_pre/clavicle.py computes the same input at inference): each base at the
# rig's rest offset Neck -> collarbone, placed in the tracked torso's frame (up: mid hip -> neck;
# left: the shoulders' line made perpendicular to up; forward = left x up) and scaled by the
# player's hips -> neck over the rig's. The collarbone (base -> tracked shoulder) carries the
# shrugs and the shoulders rolling forward. Input = target (the loss sees the same points). The
# json neck is the tracker's neck point (NECK_POINT): the offsets are from it, the scale its hips -> neck.
CLAVICLE_SHOULDERS = {"30": "2", "29": "5"}   # collarbone json id -> the tracked shoulder at its end
CLAVICLE_IDS = tuple(CLAVICLE_SHOULDERS)
CLAVICLE_SOURCES = ("8", "1", "2", "5")   # mid hip, neck, right / left shoulder
# Parent of a joint whose layout parent is dropped, instead of the nearest kept ancestor: without
# the collarbones the shoulders hang from the neck (as before them), not from Spine2 / the hips.
DROPPED_PARENT = {"2": "1", "5": "1"}
# With the collarbone joints, the json neck (1) is the tracker's neck point, below and behind the
# rig's Neck joint (relative to the shoulders): (up, forward) as shares of the rig's hips -> neck
# length. With it on the Neck joint, the bases came out too low and the collarbones raised (the
# avatar's shoulders shrugged). As datalab-skeleton's src/pose2rot/layout/clavicle.py NECK_POINT.
NECK_POINT = (-0.050, -0.042)
# data.reshape (datalab-skeleton's gbl.config["P2R_RESHAPE"], its FINETUNE.md "Body-shape
# mismatch", option E; needs the spine and collarbone joints): the tracking's rigid parts reshaped
# from the tracking's T-pose to the rig's, input and target, so the model has no shape difference to
# make up. The tracking's T-pose: the spine straight (spine_straight), the collarbones on the
# straight Spine2 -> shoulder line at the rig's share (clavicle_line_points), the shoulders around
# the neck and the hips around the mid hip as measured on the tracking (below), the rest the rig's.
# Each part's joint gets the rig's T-pose position minus the tracking's (reshape_offsets), in the
# part's frame, turned with it every frame (reshape). As datalab-skeleton's
# src/pose2rot/layout/tpose.py and processes/p_pose2rot_pre/reshape.py, the same values.
# data.own_rest (option C, datalab-skeleton's src/pose2rot/FINETUNE_C.md; excludes data.reshape):
# nothing reshaped, the loss compares bone directions with the model's rotations on the tracking's
# T-pose (tracking_tpose, the same measured values), not on the rig's: each body turned from its own rest.
# The tracking's shoulders around its neck and hips around its mid hip, upright: (up, forward,
# half width), shares of mid hip -> neck, left / right averaged (medians on tennis).
TRACKED_SHOULDERS = (-0.079, -0.006, 0.2925)
TRACKED_HIPS = (0.043, -0.0025, 0.137)
SHOULDER_SIDES = {"2": -1.0, "5": 1.0}   # tracked shoulder -> its side along left
HIP_SIDES = {"9": -1.0, "12": 1.0}       # tracked hip -> its side along left
SPINE_FACING = ("9", "12")            # right / left hip (curved target)
# Forward lean (deg, from the rest pose) of the pelvis and of each spine bone vs the observed
# hips -> neck lean "torso" (deg, in the hips' facing plane), piecewise linear; rows: pelvis,
# Spine, Spine1, Spine2. Lumbopelvic rhythm from the literature, as datalab-skeleton's
# processes/p_pose2rot_output/spine.py SPINE_LEAN["pose2rot"] (its sources there).
SPINE_LEAN = {"torso": [-30, 0, 15, 30, 45, 60, 90],
              "lean": [[-15.1, 0.0, 6.3, 15.1, 25.3, 36.2, 54.3],
                       [-24.8, 0.0, 12.1, 24.8, 37.9, 51.1, 76.5],
                       [-34.6, 0.0, 18.0, 34.6, 50.4, 65.9, 98.7],
                       [-41.7, 0.0, 21.7, 41.7, 60.7, 79.4, 119.0]]}
# data.reshape_head (with data.reshape; datalab-skeleton's gbl.config["P2R_RESHAPE_HEAD"], its FINETUNE_IKFIT.md, the
# head placed on the chest): the tracker's head stays nearly upright above the neck point on bends, so the neck (json
# neck -> head center) tilts back from the chest as the torso leans. The tracked neck direction is turned forward about
# the chest's left axis by the gap, at the frame's torso lean (_torso_lean), between the usual direction of the v1 +
# node_v2 avatar (NECK_LEAN["35"], the setup that looked right) and the tracking's own (NECK_LEAN["tracked"], the
# reshaped tracking's median): a correction, so the head's own moves (looking up at the toss) stay. Both in the chest
# frame (_part_frame), in rig axes through the same frame at the rig's rest (left +X, up +Y, forward +Z). The head center
# (the ears' midpoint) is put at its tracked distance from the neck along the corrected direction, the face points (and
# the head center joint) moved with it and turned around it by data.reshape_face_turn (default 0.75) of the correction
# (0: the tracked gaze, 1: the head keeps its angle on the neck). The gap isn't 0 upright: the tracking's T-pose gets the
# head center a little forward (a known exception there). As datalab-skeleton's processes/p_pose2rot_pre/reshape.py.
NECK_LEAN = {"torso": [1.6, 15.0, 25.4, 43.3, 50.6],
             "35": [[0.0, 0.9617, 0.274], [0.0, 0.9889, 0.1487], [0.0, 0.9969, 0.0792], [0.0, 0.9994, -0.0359], [0.0, 0.9993, -0.038]],
             "tracked_torso": [2.9, 15.4, 25.5, 42.2, 51.3],
             "tracked": [[0.0, 0.976, 0.2177], [0.0, 0.9972, -0.0746], [0.0, 0.9657, -0.2597], [0.0, 0.8975, -0.4409], [0.0, 0.88, -0.475]]}
FACE_IDS = ("0", "15", "16", "17", "18")   # nose, eyes, ears (the head center from the ears)
# data.neck_bones (with data.reshape; datalab-skeleton's gbl.config["P2R_NECK_BONES"], its FINETUNE_IKFIT.md "The neck on
# bends with the gaze kept"; meant with data.reshape_head off): the tracker keeps the head nearly upright on bends while
# the chest leans, and with one bone from the neck to the head center that tilt is all at the neck's base. The rig's
# Neck1 / Neck2 (json 36 / 37, never tracked) are added between the json neck and the head center (get_layout: only
# then, the face points' rest directions unchanged), placed after the reshaping (neck_bone_points) as
# datalab-skeleton's P2R_NECK_SPLIT poses them after its model: the neck's turn on Spine2 cut in equal parts on Neck,
# Neck1 and Neck2; the head center at the chain's end, the face points moved with it (not turned: the tracked gaze).
# The rig's rotations of Neck1 / Neck2 are theirs (to_rig_rotations; not in MIXAMO_MAP: other rigs lack them). As
# datalab-skeleton's processes/p_pose2rot_pre/neck.py and src/pose2rot/layout/neck.py.
NECK_BONES = {"36": "Neck1", "37": "Neck2"}   # json id -> rig joint, in chain order
NECK_IDS = tuple(NECK_BONES)
NECK_SOURCES = ("33", "1", *CLAVICLE_IDS, "17", "18")   # Spine2, its children (json neck, collarbones), the ears
NECK_CHEST = ("1", *CLAVICLE_IDS)   # Spine2's children: its turn
# The head center's rest position with the neck bones, from the json neck: shares of the rig's hips -> json neck (up,
# forward); datalab-skeleton's json rig without them (its calibration), fixed: its layout/neck.py HEAD_CENTER, the same.
HEAD_CENTER = (0.2689, 0.0415)
# data.fingers (needs data.rig_bvh and the collarbone joints; datalab-skeleton's gbl.config["P2R_FINGERS"], its
# src/pose2rot/FINGERS.md, run 1: no racket grip): the rig's finger joints, never tracked, put on each tracked hand
# (finger_points, after the reshaping) with a hand pose; the model poses the rig's finger bones (to_rig_rotations: not
# in MIXAMO_MAP, other rigs lack them). Layout (get_layout, only then): each finger's four joints from the knuckle (1)
# to the tip (4) hanging from the hand, after its two points (the right hand's, then the left's), at the rig's rest;
# bones 1-3 under the stream's ids for those bones (the pose-converter's), but the thumb and pinky knuckles (65-68:
# 25-28 are the tracked hand points) and the tips (69-78). Names not the rig's (25-28 have LeftHandIndex1 / ...Pinky1).
# The pose, per hand and frame, the rig's finger bones' local rotations blended from three (HAND_POSES): "idle" (the
# arm along the body, standing), "walk" (the grouped hand: walking, or the arm away from the body), "run" (the fist).
# The grouped weight (idle -> walk) is the larger of the arm's (the shoulder -> wrist line's angle from the torso's
# down, neck -> mid hip: idle up to ARM_DOWN_DEG, walk from ARM_RAISED_DEG) and the walking one (the speed, 0 -> the
# file's walking speed); the fist weight (walk -> run) from the walking speed to the running one. The speed: the mid
# hip's, horizontal, over the past SPEED_WINDOW_MS only (no look-ahead, as live). Each weight moves at most
# WEIGHT_RATE per second, frame by frame over the track (a gap over the window starts over, at that frame's weights).
# The hand's turn from the rest pose: the best fit of its two points' rest directions (and their normal) onto the
# tracked ones; the joints by forward kinematics from the tracked wrist on the rig's offsets at FINGER_TORSO's scale.
# As datalab-skeleton's processes/p_pose2rot_pre/fingers.py (frame by frame there), the same numbers.
FINGER_JOINTS = {   # hand -> (side, {finger: json ids 1-4}), in layout order
    "4": ("Right", {"Thumb": ("67", "40", "41", "74"), "Index": ("45", "46", "47", "75"), "Middle": ("51", "52", "53", "76"),
                    "Ring": ("57", "58", "59", "77"), "Pinky": ("68", "63", "64", "78")}),
    "7": ("Left", {"Thumb": ("65", "38", "39", "69"), "Index": ("42", "43", "44", "70"), "Middle": ("48", "49", "50", "71"),
                   "Ring": ("54", "55", "56", "72"), "Pinky": ("66", "60", "61", "73")}),
}
FINGER_BONES = {jid: f"{side}Hand{finger}{k + 1}" for side, fingers in FINGER_JOINTS.values()
                for finger, ids in fingers.items() for k, jid in enumerate(ids)}   # json id -> the rig's joint at it
FINGER_IDS = tuple(FINGER_BONES)
FINGER_ROTATIONS = {jid: bone for jid, bone in FINGER_BONES.items() if not bone.endswith("4")}   # the tips: a position only
FINGER_SOURCES = ("8", "1", "5", "7", "25", "26", "2", "4", "27", "28")
HAND_POINTS = {"7": ("25", "26"), "4": ("27", "28")}   # each hand's two tracked points
HAND_SHOULDERS = {"7": "5", "4": "2"}
HAND_BONES = {"7": "LeftHand", "4": "RightHand"}   # the rig's (HAND_POSES' rest_global)
# the poses (datalab-skeleton's src/joints/rigs/avatar_hand_poses.json, copied: made by its
# src/pose2rot/tools/hand_poses_from_mixamo.py from Mixamo clips on the avatar): {"speeds": {"walk", "run"} (m/s),
# "poses": {name: {bone: [x, y, z, w]}} the rig's local rotations (rest included, y-up), "rest_global": {bone: [x, y, z,
# w]} the rig's rest global rotations (the BVH has offsets only)}
HAND_POSES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "avatar_hand_poses.json")
FINGER_TORSO = 0.591    # the fingers' scale: the rig's hips -> json neck at this length (m; datalab-skeleton's calibration "8-1")
SPEED_WINDOW_MS = 500   # the speed's past window
WEIGHT_RATE = 2.0       # a weight's largest change per second
ARM_DOWN_DEG = 25.0     # the arm's angle from the body up to which the hand is idle
ARM_RAISED_DEG = 40.0   # ... from which it is grouped (the walk pose)
# data.hand_on_racket (needs data.fingers and the tracks' racket points: preprocess/malt_to_positions.py's "racket";
# datalab-skeleton's gbl.config["P2R_HAND_ON_RACKET"], its processes/p_pose2rot_pre/grip.py and src/pose2rot/racket.py,
# FINGERS.md run 2): first, on the tracked joints (track_clips, before the spine and the reshaping), frame by frame over
# the track as live (hand_on_racket). Per hand: whether it holds the racket (its grip point, the middle of its two
# points, within RACKET_NEAR of the handle takes it, past RACKET_NEAR_OUT lets go; the racket's rotation the Kabsch fit
# of RACKET_TEMPLATE on its 7 points); frames whose points are a glitch (not rigid: fit rms > RACKET_RIGID; or the held
# racket jumped off the hand: nearest grip distance grown by > RACKET_LEAVE) or missing keep the last decision and turn,
# at most RACKET_MAX_REJECT in a row (then the points are taken again; missing ones let go); the grip weight towards 1
# holding, 0 not, at GRIP_RATE per second (a track's first frame, or after GRIP_GAP_MS, at its target); the turn: the
# smallest rotation putting the grip pose's fist axis (HAND_POSES' "fist_axis", the hand bone's frame) on the handle,
# no cap, on the hand's rotation from its two points (as finger_points), recomputed on the accepted frames it holds,
# else the last (in the hand's frame), applied with the weight to the hand's two points about the wrist. The fingers'
# pose then blended towards HAND_POSES' "grip" by the weight (finger_points). As datalab-skeleton, the same numbers.
RACKET_TEMPLATE = np.array([[0, 0, 0], [0, 0, 0.2211], [0, 0, 0.704], [0.0539, 0, 0.3468], [0.1322, 0, 0.5295],
                            [-0.0539, 0, 0.3468], [-0.1322, 0, 0.5295]])   # 200-206 in the racket's frame, handle along +z
RACKET_HANDLE = 0.25      # m from the butt: the part of the racket a hand can hold
RACKET_NEAR = 0.12        # m: grip point to handle distance under which a hand takes the racket
RACKET_NEAR_OUT = 0.20    # m: ... over which a hand holding it lets go
RACKET_RIGID = 0.003      # m: rms of the template fit over which the 7 points are a glitch
RACKET_LEAVE = 0.15       # m: grip distance growth over the last accepted frame's that is a glitch
RACKET_MAX_REJECT = 10    # frames rejected in a row after which the points are taken anyway
WRIST_TO_GRIP = 0.065     # m along the handle, grip point - wrist (hand points missing)
GRIP_RATE = 12.0          # a grip weight's largest change per second
GRIP_GAP_MS = 500         # a track's frames further apart: the state starts over
# data.reshape_shoulders (with data.reshape; datalab-skeleton's gbl.config["P2R_RESHAPE_SHOULDERS"]): the shoulders (and
# the arms below them) moved further by torso lean. The tracker's neck point is locked to the shoulders, so the tracking
# never shows them dropping and rolling forward on bends as a body does: the change of each arm joint around the json
# neck from the rig's rest, in the chest frame (left, up, forward; shares of mid hip -> neck), by the torso lean, from
# the Mixamo Kettlebell Swing clip on the avatar (symmetric). The collarbone bases stay.
SHOULDER_LEAN = {"torso": [0.0, 15.0, 27.5, 42.5, 70.0],
                 "5": [[0.0, 0.0, 0.0], [-0.0067, 0.0059, 0.0146], [-0.0014, -0.0354, 0.0209], [-0.0022, -0.0466, 0.024], [-0.0025, -0.0408, 0.0251]],
                 "2": [[0.0, 0.0, 0.0], [0.0067, 0.0059, 0.0146], [0.0014, -0.0354, 0.0209], [0.0022, -0.0466, 0.024], [0.0025, -0.0408, 0.0251]]}

# Joint ids each sport's tracking provides (data.joint_ids: <sport> keeps only these). Older
# exports can carry more (the soccer skeletons_soccer.json also has 15, 16, 35); models fine-tuned on
SPORT_JOINT_IDS = {
    "soccer": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "17", "18", "19", "22"],
}

# Output on a target rig (data.rig_bvh): json joint id -> (rig joint that receives the json
# joint's rotation, rig joint at the json joint's position). The rotation goes to the rig joint
# where the same child bones branch: BODY25's neck carries both arms and the head, which on a
# Mixamo rig branch at Spine2. Position None (head center, face points): no rig joint there, the
# layout direction is kept. Rig joints not listed keep their rest rotation relative to their
# parent (spine, neck chain, clavicles, toes, fingers, twist bones, eyes).
MIXAMO_MAP = {
    "8": ("Hips", "Hips"),
    "9": ("RightUpLeg", "RightUpLeg"), "10": ("RightLeg", "RightLeg"), "11": ("RightFoot", "RightFoot"), "22": (None, "RightToe_End"),
    "12": ("LeftUpLeg", "LeftUpLeg"), "13": ("LeftLeg", "LeftLeg"), "14": ("LeftFoot", "LeftFoot"), "19": (None, "LeftToe_End"),
    "31": ("Spine", "Spine"), "32": ("Spine1", "Spine1"), "33": ("Spine2", "Spine2"),
    "1": (None, "Neck"),   # the spine joints own Spine2 now; the avatar's neck stays at rest on it
    "30": ("RightShoulder", "RightShoulder"), "29": ("LeftShoulder", "LeftShoulder"),
    "2": ("RightArm", "RightArm"), "3": ("RightForeArm", "RightForeArm"), "4": ("RightHand", "RightHand"),
    "5": ("LeftArm", "LeftArm"), "6": ("LeftForeArm", "LeftForeArm"), "7": ("LeftHand", "LeftHand"),
    "35": ("Head", None),
}
RIG_MAPS = {"mixamo": MIXAMO_MAP}

IDENTITY_6D = np.array([1, 0, 0, 0, 1, 0], dtype=np.float32)   # first two rows of I (dataset convention)


def _ref_frame(cfg):
    return cfg.get("ref_frame", cfg.get("rest_frame", 0))


def _to_y_up(p, up_axis):
    if up_axis == "y":
        return p
    if up_axis == "z":   # (x, y, z) z-up -> (x, z, -y) y-up, a proper rotation
        return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)
    raise ValueError(f"up_axis must be 'y' or 'z', got {up_axis}")


def _from_y_up(p, up_axis):
    """Inverse of _to_y_up."""
    if up_axis == "y":
        return p
    if up_axis == "z":
        return np.stack([p[..., 0], -p[..., 2], p[..., 1]], axis=-1)
    raise ValueError(f"up_axis must be 'y' or 'z', got {up_axis}")


def _axis_angles(axis, a):
    """Rotations by angles a [N] (rad) about unit axes [N,3] -> [N,3,3]."""
    K = np.zeros(axis.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -axis[..., 2], axis[..., 1], -axis[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    return np.eye(3) + np.sin(a)[..., None, None] * K + (1 - np.cos(a))[..., None, None] * K @ K


def _swings(a, b):
    """Smallest rotations taking directions a [N,3] to b [N,3] -> [N,3,3]."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    v, c = np.cross(a, b), np.sum(a * b, -1)
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    return np.eye(3) + K + K @ K / np.maximum(1.0 + c, 1e-9)[..., None, None]


def _spine_rest(layout):
    """[4,3] the rig's rest offsets mid hip -> Spine -> Spine1 -> Spine2 -> neck (y-up): the
    layout's directions of 31, 32, 33 and 1 after _layout_on_rig."""
    d = {jid: d for jid, _, _, d, _ in layout}
    return np.array([d[jid] for jid in (*SPINE_IDS, "1")], dtype=np.float64)


def clavicle_points(hips, neck, right_shoulder, left_shoulder, layout):
    """{collarbone json id: [N,3]} base points (any right-handed axes, those of the inputs [N,3]):
    the rig's rest offset Neck -> collarbone in the tracked torso's frame, scaled by hips -> neck
    over the rig's. The rig's offsets are the layout's directions after _layout_on_rig."""
    d = {jid: np.asarray(dd, dtype=np.float64) for jid, _, _, dd, _ in layout}
    rig_torso = np.linalg.norm(_spine_rest(layout).sum(0))   # the rig's hips -> neck
    torso = neck - hips
    norm = np.linalg.norm(torso, axis=-1, keepdims=True)
    up = torso / norm
    left = left_shoulder - right_shoulder
    left = left - np.sum(left * up, -1, keepdims=True) * up
    left = left / np.linalg.norm(left, axis=-1, keepdims=True)
    forward = np.cross(left, up)
    scale = norm / rig_torso
    out = {}
    for jid in CLAVICLE_IDS:
        x, y, z = d[jid] - d["1"]   # json neck -> collarbone = (Spine2 -> collarbone) - (Spine2 -> json neck): (left, up, forward)
        out[jid] = neck + scale * (x * left + y * up + z * forward)
    return out


def _layout_rest(layout):
    """{json id: [3]} the layout's rest positions (y-up, root at 0): its directions after
    _layout_on_rig are the rig's offsets wherever both ends are rig joints (the json neck at the
    tracker's neck point with the collarbone joints)."""
    out = {}
    for jid, _, par, d, _ in layout:
        out[jid] = np.zeros(3) if par is None else out[par] + np.asarray(d, dtype=np.float64)
    return out


def _part_frame(up, side):
    """[N,3,3] rows (left, up, forward): side [N,3] made perpendicular to up [N,3], forward = left
    x up (the rig's axes: left +X, up +Y, forward +Z)."""
    left = side - np.sum(side * up, -1, keepdims=True) * up
    left = left / np.linalg.norm(left, axis=-1, keepdims=True)
    return np.stack([left, up, np.cross(left, up)], axis=1)


def clavicle_line_shares(layout):
    """{collarbone json id: share of the Spine2 -> shoulder line at the collarbone}: the rig's
    T-pose distances Spine2 -> collarbone over Spine2 -> shoulder."""
    rest = _layout_rest(layout)
    return {jid: float(np.linalg.norm(rest[jid] - rest["33"]) / np.linalg.norm(rest[shoulder] - rest["33"]))
            for jid, shoulder in CLAVICLE_SHOULDERS.items()}


def clavicle_line_points(spine2, right_shoulder, left_shoulder, layout):
    """{collarbone json id: [N,3]} (data.reshape): on the straight Spine2 -> tracked shoulder line
    at the rig's share (any axes, those of the inputs)."""
    shoulders = {"2": right_shoulder, "5": left_shoulder}
    return {jid: spine2 + share * (shoulders[CLAVICLE_SHOULDERS[jid]] - spine2)
            for jid, share in clavicle_line_shares(layout).items()}


def reshape_offsets(layout):
    """{json id: [3] (left, up, forward)} what the reshaping adds to each rigid part's joint, in its
    part's frame, shares of mid hip -> neck: the rig's T-pose position minus the tracking's, the
    hips around the mid hip, the shoulders, collarbones and spine joints around the neck."""
    rest = _layout_rest(layout)

    # step 1: the rig's T-pose frame (up along mid hip -> json neck, left +X made perpendicular)
    length = np.linalg.norm(rest["1"] - rest["8"])
    up = (rest["1"] - rest["8"]) / length
    axes = _part_frame(up[None], np.array([[1.0, 0.0, 0.0]]))[0]
    local = lambda vector: axes @ vector / length

    # step 2: hips and shoulders: the rig's minus the tracking's measured ones
    offsets = {}
    for sides, (height, ahead, half_width), origin in ((HIP_SIDES, TRACKED_HIPS, "8"), (SHOULDER_SIDES, TRACKED_SHOULDERS, "1")):
        for jid, side in sides.items():
            offsets[jid] = local(rest[jid] - rest[origin]) - np.array([side * half_width, height, ahead])

    # step 3: collarbones: the rig's minus the tracking's on its straight Spine2 -> shoulder line.
    # The line starts at the straight line's Spine2, not the reshaped one: reshape moves Spine2 by a
    # constant in the same chest frame, which would only shift the line point by a constant there,
    # cancelled by the offset: the same collarbone either way
    height, ahead, half_width = TRACKED_SHOULDERS
    lengths = np.linalg.norm(_spine_rest(layout), axis=-1)
    shares = np.cumsum(lengths)[:-1] / lengths.sum()
    spine2 = np.array([0.0, shares[-1] - 1.0, 0.0])   # on the straight line, from the neck
    for jid, share in clavicle_line_shares(layout).items():
        tracked_shoulder = np.array([SHOULDER_SIDES[CLAVICLE_SHOULDERS[jid]] * half_width, height, ahead])
        offsets[jid] = local(rest[jid] - rest["1"]) - (spine2 + share * (tracked_shoulder - spine2))

    # step 4: spine joints: the rig's minus their point on the straight mid hip -> neck line (the rest
    # curve, resized with the torso: the neck stays the tracked one)
    for jid, share in zip(SPINE_IDS, shares):
        offsets[jid] = local(rest[jid] - (rest["8"] + share * (rest["1"] - rest["8"])))
    return offsets


def _interp_rows(x, xs, rows):
    """[N,3]: each column of rows [K,3] interpolated at x [N] over xs [K] (np.interp: clamped at the ends)."""
    rows = np.asarray(rows, dtype=np.float64)
    return np.stack([np.interp(x, xs, rows[:, k]) for k in range(rows.shape[1])], axis=-1)


def _torso_lean(points, up):
    """[N] the mid hip -> neck lean from vertical (deg, + forward) in the hips' facing plane; up [3] the vertical."""
    left = points["12"] - points["9"]   # right -> left hip, made horizontal
    left = left - (left @ up)[:, None] * up
    left = left / np.linalg.norm(left, axis=-1, keepdims=True)
    forward = np.cross(left, up)
    torso = points["1"] - points["8"]
    return np.degrees(np.arctan2(np.sum(torso * forward, -1), torso @ up))


def _rest_chest(layout):
    """[3,3] the chest frame (_part_frame) of the rig's rest pose, rows in rig axes: the head's tables' frame."""
    rest = _layout_rest(layout)
    torso = rest["1"] - rest["8"]
    return _part_frame((torso / np.linalg.norm(torso))[None], (rest["5"] - rest["2"])[None])[0]


def _place_head(out, chest, lean, layout, face_turn):
    """data.reshape_head (NECK_LEAN): the face points (and the head center joint) of out {json id: [N,3]} moved so
    that the head center sits along the tracked neck direction turned by the gap at the lean [N], at its tracked
    distance from the neck, and turned around it by face_turn of the gap; chest [N,3,3] the frames before the moves.
    No move where a needed joint is missing (NaN)."""
    if not all(jid in out for jid in ("1", "17", "18")):
        return
    neck = np.asarray(out["1"], dtype=np.float64)
    head = (np.asarray(out["17"], dtype=np.float64) + np.asarray(out["18"], dtype=np.float64)) / 2

    # step 1: the gap at each frame's lean, v1 + node_v2 - tracking (both in the chest's up / forward plane, rig axes)
    reference, usual = _interp_rows(lean, NECK_LEAN["torso"], NECK_LEAN["35"]), _interp_rows(lean, NECK_LEAN["tracked_torso"], NECK_LEAN["tracked"])
    gap = np.arctan2(reference[:, 2], reference[:, 1]) - np.arctan2(usual[:, 2], usual[:, 1])   # + forward

    # step 2: the turns about the chest's left axis (rig +X, in the points' axes): the neck's, the face points' share
    axis = np.einsum("nij,i->nj", chest, _rest_chest(layout) @ np.array([1.0, 0.0, 0.0]))
    neck_turn, face = _axis_angles(axis, gap), _axis_angles(axis, face_turn * gap)

    # step 3: the head center there, the face points moved with it and turned around it
    placed = neck + np.einsum("nij,nj->ni", neck_turn, head - neck)
    for jid in (*FACE_IDS, "35"):
        if jid in out:
            point = np.asarray(out[jid], dtype=np.float64)
            moved = placed + np.einsum("nij,nj->ni", face, point - head)
            out[jid] = np.where(np.isfinite(moved).all(-1, keepdims=True), moved, point)


def reshape(points, layout, cfg=None):
    """{json id: [N,3]} (any right-handed axes, z-up court or y-up: cfg's up_axis) -> the same, reshaped
    (data.reshape): each rigid part's joint moved by its offset (reshape_offsets) in its part's
    frame, scaled by mid hip -> neck: the hips (pelvis frame: left along the hips' line) with the
    legs below, the shoulders (chest frame: left along the shoulders' line) with the arms, the
    collarbones and the spine joints (chest frame) alone, the spine from the straight line onto the
    rig's rest curve (the spine bones measured on the input then have the curve's lengths: the
    spine target's, datalab-skeleton's FINETUNE.md "Spine bone lengths vs the curved target").
    cfg (the data config): data.reshape_shoulders, the shoulders' change by torso lean on top
    (SHOULDER_LEAN); data.reshape_head (+ data.reshape_face_turn), the head placed on the chest
    (NECK_LEAN, after the moves). Frames and lean from the joints before any move; no move where one
    of them is missing (NaN). The mid hip, neck (and, without data.reshape_head, the head and face)
    don't move."""
    cfg = cfg or {}
    point = lambda jid: np.asarray(points[jid], dtype=np.float64)
    torso = point("1") - point("8")
    length = np.linalg.norm(torso, axis=-1, keepdims=True)
    up = torso / length
    chest = _part_frame(up, point("5") - point("2"))
    pelvis = _part_frame(up, point("12") - point("9"))
    head, shoulders = bool(cfg.get("reshape_head")), bool(cfg.get("reshape_shoulders"))
    if head or shoulders:
        vertical = {"z": np.array([0.0, 0.0, 1.0]), "y": np.array([0.0, 1.0, 0.0])}[cfg.get("up_axis", "z")]
        lean = _torso_lean({jid: point(jid) for jid in ("8", "1", "9", "12")}, vertical)
    children = {}
    for jid, _, par, _, _ in layout:
        children.setdefault(par, []).append(jid)
    below = lambda jid: [joint for child in children.get(jid, []) for joint in (child, *below(child))]
    out = dict(points)
    for jid, offset in reshape_offsets(layout).items():
        frame = pelvis if jid in HIP_SIDES else chest
        move = length * np.einsum("nij,i->nj", frame, offset)
        if shoulders and jid in SHOULDER_SIDES:   # the shoulders' change at this lean, on top of their constant offset
            move = move + length * np.einsum("nij,ni->nj", frame, _interp_rows(lean, SHOULDER_LEAN["torso"], SHOULDER_LEAN[jid]))
        move = np.where(np.isfinite(move).all(-1, keepdims=True), move, 0.0)
        for joint in [jid] + ([] if jid in CLAVICLE_IDS or jid in SPINE_IDS else below(jid)):
            if joint in out:
                out[joint] = np.asarray(out[joint], dtype=np.float64) + move
    if head:
        _place_head(out, chest, lean, layout, float(cfg.get("reshape_face_turn", 0.75)))
    return out


def clavicle_targets(spine2, neck, right_shoulder, left_shoulder, layout, lengths):
    """{collarbone json id: [N,3]} target collarbone joints (data.reshape; any right-handed axes):
    carried by the target's Spine2 with no turn of their own, at the rig's T-pose direction in
    Spine2's frame (up along Spine2 -> neck, left along the shoulders' line made perpendicular),
    at the input's Spine2 -> collarbone lengths {json id: length} (the bone lengths are measured on
    the input, build_sample: the target stays reachable)."""
    rest = _layout_rest(layout)
    rest_up = (rest["1"] - rest["33"]) / np.linalg.norm(rest["1"] - rest["33"])
    rest_axes = _part_frame(rest_up[None], np.array([[1.0, 0.0, 0.0]]))[0]
    up = (neck - spine2) / np.linalg.norm(neck - spine2, axis=-1, keepdims=True)
    axes = _part_frame(up, left_shoulder - right_shoulder)
    out = {}
    for jid in CLAVICLE_IDS:
        direction = rest_axes @ ((rest[jid] - rest["33"]) / np.linalg.norm(rest[jid] - rest["33"]))
        out[jid] = spine2 + lengths[jid] * np.einsum("nij,i->nj", axes, direction)
    return out


def upright_frames(torso, cfg):
    """[N] bool: the frames whose torso [N,3] (mid hip -> neck, y-up) is within
    data.length_upright_deg of vertical, where the bone lengths are measured with data.reshape (the
    tracked torso shortens on leans, the back curving: an all-frames median gives a spine too short
    for the spine target upright; datalab-skeleton's p_pose2rot_gpu/stream.py does the same). Every
    frame without data.reshape, without the option, or when fewer than data.min_frames are upright."""
    every = np.ones(len(torso), dtype=bool)
    degrees = cfg.get("length_upright_deg") or 0
    if not cfg.get("reshape") or not degrees:
        return every
    upright = torso[:, 1] >= np.cos(np.radians(degrees)) * np.linalg.norm(torso, axis=-1)
    return upright if upright.sum() >= cfg.get("min_frames", 16) else every


def spine_straight(hips, neck, rest):
    """Input spine joints [3][N,3] (y-up): on the mid hip -> neck line at the rest bone shares."""
    lengths = np.linalg.norm(rest, axis=-1)
    shares = np.cumsum(lengths)[:-1] / lengths.sum()
    return [hips + share * (neck - hips) for share in shares]


def _hips_facing(right_hip, left_hip):
    """(side [N,3], facing [N,3,3]) the hips' left, horizontal, and the rest frame -> the hips'
    facing (rest: left +X, up +Y, forward +Z)."""
    up = np.array([0.0, 1.0, 0.0])
    side = left_hip - right_hip
    side[:, 1] = 0
    norm = np.linalg.norm(side, axis=-1, keepdims=True)
    side = np.where(norm > 1e-6, side / np.maximum(norm, 1e-12), [1.0, 0.0, 0.0])
    forward = np.cross(side, up)
    return side, np.stack([side, np.broadcast_to(up, side.shape), forward], axis=-1)


def _bent_chain(hips, side, facing, offsets, torso_lean):
    """[4][N,3] the chain mid hip -> Spine -> Spine1 -> Spine2 -> neck from the rest offsets [4,3],
    each bone leant forward by SPINE_LEAN at the torso leans [N] (deg), on the hips' facing."""
    point, chain = hips, []
    for offset, row in zip(offsets, SPINE_LEAN["lean"]):   # about the left axis: up tilts forward
        lean = _axis_angles(side, np.radians(np.interp(torso_lean, SPINE_LEAN["torso"], row)))
        point = point + np.einsum("nij,j->ni", lean @ facing, offset)
        chain.append(point)
    return chain


def _fit_on_neck(hips, neck, chain):
    """[3][N,3] the chain's spine joints turned about the mid hip (smallest rotation) so its top
    points at the neck, and scaled so it lands on it (1 when it already spans mid hip -> neck)."""
    torso, end = neck - hips, chain[-1] - hips
    fit = _swings(end, torso) * (np.linalg.norm(torso, axis=-1) / np.linalg.norm(end, axis=-1))[:, None, None]
    return [hips + np.einsum("nij,nj->ni", fit, p - hips) for p in chain[:-1]]


def spine_curved(hips, neck, right_hip, left_hip, rest):
    """Target spine joints [3][N,3] (y-up): the rest chain on the hips' facing, bent by SPINE_LEAN,
    fitted onto the neck (smallest rotation + uniform scale about the mid hip)."""
    side, facing = _hips_facing(right_hip, left_hip)
    torso = neck - hips
    torso_lean = np.degrees(np.arctan2(np.sum(torso * facing[..., 2], -1), torso[:, 1]))
    return _fit_on_neck(hips, neck, _bent_chain(hips, side, facing, rest, torso_lean))


SPINE_CURVE_MAX = 3.0   # spine_fixed: the largest curve factor (beyond: out of reach, resized)


def _chain_span(lengths, angles, factor):
    """[N] the span of a planar chain of bones [K] lengths at angles [N,K] (rad) from its chord
    line, the angles times factor [N]."""
    scaled = angles * factor[:, None]
    return np.hypot(np.sum(lengths * np.cos(scaled), -1), np.sum(lengths * np.sin(scaled), -1))


def spine_fixed(hips, neck, right_hip, left_hip, rest, lengths):
    """(target spine joints [3][N,3] (y-up), curve factors [N], [N] bool frames out of reach) with
    data.reshape: the rest chain at the clip's bone lengths [4] (mid hip -> Spine -> Spine1 ->
    Spine2 -> neck, build_sample's: the input's spine on the rest curve, upright frames), not
    resized. Bent by SPINE_LEAN at the torso's lean (as spine_curved), then its curve scaled so it
    spans exactly the tracked mid hip -> neck: each bone's angle to the chain's chord line times
    one factor (above 1: the tracked torso shorter, more curve; below 1: longer, 0: straight), so
    the table sets the curve's shape and the tracked shortening its amount; then turned onto the
    neck. The span shortens as the factor grows (the bones' angles stay well below 90°): bisection.
    Out of reach: longer than the bones' total (the straight chain, stretched) or shorter than
    SPINE_CURVE_MAX's chain (that chain, resized): spine_curved's fit. datalab-skeleton's
    FINETUNE.md "Spine bone lengths vs the curved target"."""
    offsets = rest / np.linalg.norm(rest, axis=-1, keepdims=True) * np.asarray(lengths, dtype=np.float64)[:, None]

    # step 1: the table's chain at the torso's lean, as spine_curved
    side, facing = _hips_facing(right_hip, left_hip)
    torso = neck - hips
    torso_lean = np.degrees(np.arctan2(np.sum(torso * facing[..., 2], -1), torso[:, 1]))
    chain = _bent_chain(hips, side, facing, offsets, torso_lean)

    # step 2: its bones' angles to its chord line, in its plane (the bends are about the hips' left)
    bones = np.stack([b - a for a, b in zip([hips] + chain[:-1], chain)], axis=1)   # [N,4,3]
    along = (chain[-1] - hips) / np.linalg.norm(chain[-1] - hips, axis=-1, keepdims=True)
    across = np.cross(side, along)
    angles = np.arctan2(np.einsum("nkj,nj->nk", bones, across), np.einsum("nkj,nj->nk", bones, along))

    # step 3: the factor whose span is the tracked distance (bisection; clamped out of reach)
    distance = np.linalg.norm(torso, axis=-1)
    bone_lengths = np.linalg.norm(offsets, axis=-1)
    low, high = np.zeros(len(distance)), np.full(len(distance), SPINE_CURVE_MAX)
    for _ in range(40):
        middle = 0.5 * (low + high)
        longer = _chain_span(bone_lengths, angles, middle) > distance   # still too long: more curve
        low, high = np.where(longer, middle, low), np.where(longer, high, middle)
    factor = 0.5 * (low + high)
    most_curved = _chain_span(bone_lengths, angles, np.full(len(distance), SPINE_CURVE_MAX))
    out_of_reach = (distance > bone_lengths.sum()) | (distance < most_curved)

    # step 4: the chain with its scaled angles, from the mid hip, turned onto the neck
    scaled = angles * factor[:, None]
    steps = bone_lengths[:, None] * (np.cos(scaled)[..., None] * along[:, None] + np.sin(scaled)[..., None] * across[:, None])
    joints = hips[:, None] + np.cumsum(steps, axis=1)   # [N,4,3] Spine, Spine1, Spine2, neck
    return _fit_on_neck(hips, neck, [joints[:, k] for k in range(4)]), factor, out_of_reach


def _yaw_to_face_z(P, names, frame):
    """Rotate about Y so the character faces +Z at `frame` (left = +X, like the zoo rigs)."""
    idx = {n: i for i, n in enumerate(names)}
    for l, r in (("LeftUpLeg", "RightUpLeg"), ("LeftArm", "RightArm")):
        if l in idx and r in idx:
            left = P[frame, idx[l]] - P[frame, idx[r]]
            break
    else:
        logger.warning("no left/right pair to find the facing direction; keeping the input yaw")
        return P
    left[1] = 0.0
    fwd = np.cross(left / np.linalg.norm(left), [0.0, 1.0, 0.0])   # left x up = forward
    a = -np.arctan2(fwd[0], fwd[2])
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return P @ R.T


def load_rig(cfg):
    """Target rig (data.rig_bvh: a rest-pose BVH, Y-up, facing +Z, left = +X, e.g. an avatar's
    zoo/characters_face_zplus/<name>/rest.bvh) and its json joint map (data.rig_map). None if unset."""
    if not cfg.get("rig_bvh"):
        return None
    anim, names, _ = BVH.load(cfg["rig_bvh"])
    rest = np.zeros((len(names), 3))
    for j, p in enumerate(anim.parents):
        rest[j] = anim.offsets[j] + (rest[p] if p >= 0 else 0.0)
    m = cfg.get("rig_map", "mixamo")
    m = RIG_MAPS[m] if isinstance(m, str) else m
    idx = {n.split(":")[-1]: i for i, n in enumerate(names)}   # "mixamorig:Hips" -> "Hips"
    missing = {n for v in m.values() for n in v if n is not None and n not in idx}
    if missing:
        raise RuntimeError(f"rig_map joints not in {cfg['rig_bvh']}: {sorted(missing)}")
    return {"names": names, "parents": np.asarray(anim.parents), "offsets": anim.offsets, "rest": rest,
            "idx": idx, "map": m}


def _swing(a, b):
    """Smallest rotation taking direction a to direction b, [3] -> [3,3]."""
    a = np.asarray(a, dtype=np.float64) / np.linalg.norm(a)
    b = np.asarray(b, dtype=np.float64) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / max(1.0 + c, 1e-9)


def _json_neck_position(rig):
    """[3] the json neck's rest position with the collarbone joints: the rig's Neck joint moved by
    NECK_POINT (as datalab-skeleton's layout.clavicle.get_json_neck_position)."""
    neck = rig["rest"][rig["idx"][rig["map"]["1"][1]]]
    torso = np.linalg.norm(neck - rig["rest"][rig["idx"][rig["map"]["8"][1]]])
    up, forward = NECK_POINT
    return neck + torso * np.array([0.0, up, forward])


def _layout_on_rig(layout, rig):
    """Rest directions taken from the rig wherever both ends of the bone are rig joints; the
    others (hand points, head center, face points: no rig joint) keep their layout direction
    turned like their parent bone was (layout -> rig), so e.g. the hand points follow the rig's
    hand. As datalab-skeleton's src/pose2rot/rig.py, RigRest.rest_dirs_on_rig, whose inference
    gives the model these directions. With the collarbone joints the json neck sits at
    _json_neck_position, not at the rig's Neck joint."""
    pos = {jid: rig["map"].get(jid, (None, None))[1] for jid, *_ in layout}
    clavicles = set(CLAVICLE_IDS) <= set(pos)
    neck = _json_neck_position(rig) if clavicles else None
    at = lambda jid: neck if jid == "1" and clavicles else rig["rest"][rig["idx"][pos[jid]]]
    turn = {}   # json id -> rotation of its bone, layout -> rig (parents before children)
    out = []
    for jid, name, par, d, f in layout:
        if par is None:
            turn[jid] = np.eye(3)
        elif pos[jid] and pos.get(par):
            rig_d = at(jid) - at(par)
            # the neck's layout direction is the hips -> neck one: with the spine joints between
            # them, its turn (carried by the head center and the face) stays the hips -> neck line's,
            # as without them (datalab-skeleton's src/pose2rot/rest.py, data.spine = "pre")
            to = at(jid) - at("8") if jid == "1" and par in SPINE_IDS else rig_d
            turn[jid] = _swing(d, to)
            d = tuple(rig_d)
        else:
            turn[jid] = turn[par]
            d = tuple(turn[par] @ np.asarray(d, dtype=np.float64))
        out.append((jid, name, par, d, f))
    return out


def to_rig_rotations(rot6d, clip, rig):
    """Local rotations [T,J,6] on the json rig -> local rotations [T,R,6] on the target rig.
    Each mapped rig joint gets the global rotation of its json joint; the others keep their rest
    rotation relative to their parent. Valid because the json rig's rest directions are the rig's."""
    M = rotation_6d_to_matrix(torch.from_numpy(np.asarray(rot6d, dtype=np.float64))).numpy()
    G = np.zeros_like(M)
    for j, p in enumerate(clip["parents"]):
        G[:, j] = M[:, j] if p < 0 else G[:, p] @ M[:, j]
    owner = {rig["idx"][rig["map"][jid][0]]: k for k, jid in enumerate(clip["ids"])
             if rig["map"].get(jid, (None,))[0]}
    if set(NECK_IDS) <= set(clip["ids"]):   # data.neck_bones: Neck1 / Neck2 theirs, the json neck's bone the rig's Neck
        owner.update({rig["idx"][bone]: clip["ids"].index(jid) for jid, bone in NECK_BONES.items()})
        owner[rig["idx"][rig["map"]["1"][1]]] = clip["ids"].index("1")
    if set(FINGER_IDS) <= set(clip["ids"]):   # data.fingers: the finger bones 1-3 theirs
        owner.update({rig["idx"][bone]: clip["ids"].index(jid) for jid, bone in FINGER_ROTATIONS.items()})
    T, R = len(M), len(rig["names"])
    Ga, La = np.zeros((T, R, 3, 3)), np.zeros((T, R, 3, 3))
    for a, p in enumerate(rig["parents"]):
        if a in owner:
            Ga[:, a] = G[:, owner[a]]
        else:
            Ga[:, a] = np.eye(3) if p < 0 else Ga[:, p]
        La[:, a] = Ga[:, a] if p < 0 else np.swapaxes(Ga[:, p], -1, -2) @ Ga[:, a]
    return La[:, :, :2, :].reshape(T, R, 6).astype(np.float32)   # first two rows (dataset convention)


def _bad_frames(P, parents):
    """Frames with a collapsed or exploded bone (tracker re-init, glitches): any bone of zero
    length or outside [1/3, 3] x its median length over the track."""
    L = np.linalg.norm(P[:, 1:] - P[:, parents[1:]], axis=-1)
    med = np.median(L, axis=0)
    return ~np.isfinite(P).all(axis=(1, 2)) | ((L < 1e-6) | (L > 3 * med) | (L < med / 3)).any(axis=1)


def _split_at(run, bad):
    out, cur = [], []
    for i in run:
        if not bad[i]:
            cur.append(i)
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def _split_runs(ts, max_gap):
    runs, cur = [], [0]
    for i in range(1, len(ts)):
        if ts[i] - ts[i - 1] <= max_gap:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    return runs


def solve_frame_rotations(offsets, parents, pos, fold=None):
    """Local rotations (row 6D, dataset convention) of one frame relative to a rest pose whose
    rotations are identity. offsets [J,3] rest bone offsets, pos [J,3] joint positions,
    fold [J] optional fold direction of hinge joints (see BODY25_LAYOUT)."""
    J = len(parents)
    children = [[c for c in range(J) if parents[c] == j] for j in range(J)]
    fold = fold or [None] * J

    def frame(u, n):        # orthonormal basis (columns) from a bone direction and a plane normal
        a = u / np.linalg.norm(u)
        b = n - a * (a @ n)
        b = b / np.linalg.norm(b)
        return np.stack([a, b, np.cross(a, b)], axis=1)

    def kabsch(src, dst):   # rotation R minimizing sum |R src_i - dst_i|^2
        U, _, Vt = np.linalg.svd(src.T @ dst)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T

    def swing(a, b):        # smallest rotation taking direction a to direction b
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        v, c = np.cross(a, b), float(a @ b)
        if np.linalg.norm(v) < 1e-9:
            return np.eye(3) if c > 0 else -np.eye(3)
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + K + K @ K / (1.0 + c)

    R_glob = [None] * J
    for j in range(J):   # parents come before children
        R_par = np.eye(3) if parents[j] < 0 else R_glob[parents[j]]
        C = children[j]
        if len(C) >= 2:
            R_glob[j] = kabsch(offsets[C], pos[C] - pos[j])
        elif len(C) == 1:
            R_glob[j] = swing(R_par @ offsets[C[0]], pos[C[0]] - pos[j]) @ R_par
            c = C[0]
            if fold[c] is not None and len(children[c]) == 1:
                # two-bone limb j -> c -> g: align the bend plane with the hinge (unless nearly straight)
                g = children[c][0]
                upper, lower = pos[c] - pos[j], pos[g] - pos[c]
                n = np.cross(upper, lower)
                if np.linalg.norm(n) > 0.05 * np.linalg.norm(upper) * np.linalg.norm(lower):
                    n_rest = np.cross(offsets[c], np.asarray(fold[c], dtype=np.float64))
                    R_glob[j] = frame(upper, n) @ frame(offsets[c], n_rest).T
        else:
            R_glob[j] = R_par   # leaf: nothing observable, keep the parent's orientation
    local = [R_glob[j] if parents[j] < 0 else R_glob[parents[j]].T @ R_glob[j] for j in range(J)]
    return np.stack([L.reshape(9)[:6] for L in local]).astype(np.float32)


def get_layout(cfg, rig):
    layout = cfg.get("layout", "body25")
    layout = LAYOUTS[layout] if isinstance(layout, str) else layout
    layout = [tuple(x) + (None,) * (5 - len(x)) for x in layout]  # (id, name, parent[, rest_dir[, fold]])
    if rig is not None:
        layout = _layout_on_rig(layout, rig)
    if cfg.get("neck_bones"):
        if rig is None or not set(CLAVICLE_IDS) <= {jid for jid, *_ in layout}:
            raise RuntimeError("data.neck_bones needs data.rig_bvh and the collarbone joints")
        layout = _add_neck_bones(layout, rig)
    if cfg.get("fingers"):
        if rig is None or not set(CLAVICLE_IDS) <= {jid for jid, *_ in layout}:
            raise RuntimeError("data.fingers needs data.rig_bvh and the collarbone joints (the json neck: the scale)")
        layout = _add_fingers(layout, rig)
    return layout


def _add_fingers(layout, rig):
    """layout (after _layout_on_rig) with the finger joints (data.fingers) after each hand's two points, their
    directions the rig's offsets (hand -> knuckle -> ... -> tip)."""
    missing = sorted(bone for bone in FINGER_BONES.values() if bone not in rig["idx"])
    if missing:
        raise RuntimeError(f"data.fingers: rig joints missing from {rig['names'][:1]}...: {missing}")
    at = lambda bone: rig["rest"][rig["idx"][bone]]
    out = []
    for row in layout:
        out.append(row)
        for hand, (side, fingers) in FINGER_JOINTS.items():
            if row[0] != HAND_POINTS[hand][-1]:
                continue
            for finger, ids in fingers.items():
                parent, parent_bone = hand, rig["map"][hand][1]
                for k, jid in enumerate(ids):
                    out.append((jid, f"{side}{finger}{k + 1}", parent, tuple(at(FINGER_BONES[jid]) - at(parent_bone)), None))
                    parent, parent_bone = jid, FINGER_BONES[jid]
    return out


def _add_neck_bones(layout, rig):
    """layout (after _layout_on_rig) with the neck bones (data.neck_bones) inserted before the head center, which hangs
    from Neck2: their directions the rig's offsets json neck -> Neck1 -> Neck2, then Neck2 -> the head center at
    HEAD_CENTER. The face points keep theirs (taken without the neck bones)."""
    neck = _json_neck_position(rig)
    up, forward = HEAD_CENTER
    center = neck + np.linalg.norm(neck - rig["rest"][rig["idx"][rig["map"]["8"][1]]]) * np.array([0.0, up, forward])
    chain = [neck, *(rig["rest"][rig["idx"][bone]] for bone in NECK_BONES.values()), center]
    parents = ["1", *NECK_IDS]
    out = []
    for jid, name, par, d, f in layout:
        if jid == "35":
            out += [(nid, bone, parent, tuple(chain[k + 1] - chain[k]), None)
                    for k, (nid, bone, parent) in enumerate(zip(NECK_IDS, NECK_BONES.values(), parents))]
            par, d = NECK_IDS[-1], tuple(chain[-1] - chain[-2])
        out.append((jid, name, par, d, f))
    return out


def _kabsch_batch(src, dst):
    """Rotations R [N,3,3] minimizing sum |R src_i - dst_i|^2, src [K,3] (the same for all), dst [N,K,3]."""
    U, _, Vt = np.linalg.svd(np.einsum("ki,nkj->nij", src, dst))
    V, Ut = np.swapaxes(Vt, -1, -2), np.swapaxes(U, -1, -2)
    d = np.sign(np.linalg.det(V @ Ut))
    return V @ (np.eye(3) * np.stack([np.ones_like(d), np.ones_like(d), d], -1)[:, None, :]) @ Ut


def _turn_power(R, t):
    """Rotations [N,3,3] by t times the angle of R [N,3,3] (same axis; angles below 180 deg)."""
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)   # 2 sin(angle) axis
    angle = np.arctan2(np.linalg.norm(v, axis=-1) / 2, (np.trace(R, axis1=1, axis2=2) - 1) / 2)
    axis = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    return _axis_angles(axis, t * angle)


def neck_bone_points(points, layout):
    """data.neck_bones: {json id: [N,3]} (any right-handed axes, those of points, e.g. the reshaped input; NECK_SOURCES
    needed) -> ({neck bone id: [N,3]}, move [N,3]: the head center's and face points' move). NaN where a source is
    missing. layout: get_layout's with the neck bones (the rig's rest chain).
      - Spine2's turn: the best fit of its children's rest offsets (json neck, collarbones) onto the tracked ones;
      - the neck's turn: the json neck -> head center line from its rest direction on Spine2, its twist Spine2's;
      - the neck's turn relative to Spine2 cut in equal parts on Neck, Neck1, Neck2 (in the rest pose's axes); the json
        bones along the chain's rest offsets turned by them, scaled by the frame's neck -> head center over the rig's;
      - the head center (the ears' midpoint) moved to the chain's end."""
    rest = _layout_rest(layout)
    chain = [rest[jid] for jid in ("1", *NECK_IDS, "35")]
    offsets = [b - a for a, b in zip(chain[:-1], chain[1:])]
    line = rest["35"] - rest["1"]
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    point = lambda jid: np.asarray(points[jid], dtype=np.float64)
    neck, center = point("1"), (point("17") + point("18")) / 2
    tracked = np.stack([point(jid) - point("33") for jid in NECK_CHEST], axis=1)   # [N,3,3]
    ok = np.isfinite(tracked).all(axis=(1, 2)) & np.isfinite(center).all(-1)

    # step 1: Spine2's turn (rig axes -> the points' axes), then the neck's, its twist Spine2's
    spine2_turn = np.tile(np.eye(3), (len(neck), 1, 1))
    spine2_turn[ok] = _kabsch_batch(unit(np.array([rest[jid] - rest["33"] for jid in NECK_CHEST])), unit(tracked[ok]))
    neck_turn = spine2_turn.copy()
    neck_turn[ok] = _swings(spine2_turn[ok] @ line, center[ok] - neck[ok]) @ spine2_turn[ok]

    # step 2: the neck's turn on Spine2, one part per bone (Neck, Neck1, Neck2); each bone's turn (rest -> posed)
    part = _turn_power(np.swapaxes(spine2_turn, -1, -2) @ neck_turn, 1 / len(offsets))
    turns, turn = [], spine2_turn
    for _ in offsets:
        turn = turn @ part
        turns.append(turn)

    # step 3: the chain posed at the frame's scale
    scale = np.linalg.norm(center - neck, axis=-1, keepdims=True) / np.linalg.norm(line)
    position, out = neck, {}
    for jid, turn, offset in zip((*NECK_IDS, "35"), turns, offsets):
        position = position + scale * (turn @ offset)
        out[jid] = np.where(ok[:, None], position, np.nan)
    move = out.pop("35") - center
    return out, move

def _quat_matrices(q):
    """[..., 4] quaternions (x, y, z, w) -> [..., 3, 3]."""
    q = np.asarray(q, dtype=np.float64)
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _slerp(start, end, share):
    """[..., 4] unit quaternions from start towards end (signs aligned) by share ([..., 1], 0..1)."""
    angle = np.arccos(np.clip(np.sum(start * end, axis=-1, keepdims=True), -1.0, 1.0))
    sin = np.sin(angle)
    small = sin < 1e-6   # nearly the same rotation: linear is exact enough
    weight_start = np.where(small, 1.0 - share, np.sin((1.0 - share) * angle) / np.where(small, 1.0, sin))
    weight_end = np.where(small, share, np.sin(share * angle) / np.where(small, 1.0, sin))
    out = weight_start * start + weight_end * end
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def _aligned(quats, reference):
    """quats with the signs of reference ([..., 4]): the blend between them goes the short way round."""
    return quats * np.sign(np.sum(quats * reference, axis=-1, keepdims=True))


def _towards_at(current, target, elapsed, rate):
    """current moved towards target by rate * elapsed (s) at most; target itself without a current."""
    if current is None:
        return target
    step = rate * elapsed
    return current + float(np.clip(target - current, -step, step))


def _towards(current, target, elapsed):
    """current moved towards target by WEIGHT_RATE * elapsed (s) at most; target itself without a current."""
    if current is None:
        return target
    step = WEIGHT_RATE * elapsed
    return current + float(np.clip(target - current, -step, step))


def _hand_weights(ts, point, ok, walk_speed, run_speed):
    """data.fingers: per frame of a track (ts [N] ms, sorted; point {json id: [N,3]} y-up; ok [N] the frames with every
    source) the grouped weight per hand ({hand: [N]}) and the fist weight ([N]), frame by frame as live (the speed
    over the past window, the rates; a gap over the window starts over). 0 on the frames not ok."""
    grouped, fist = {hand: np.zeros(len(ts)) for hand in HAND_POINTS}, np.zeros(len(ts))
    history, last, fist_weight, grouped_weight = deque(), None, None, {}
    for i in np.flatnonzero(ok):
        timestamp = int(ts[i])
        if last is None or timestamp - last > SPEED_WINDOW_MS:   # first frame, or a gap: start over
            history, last, fist_weight, grouped_weight = deque(), timestamp, None, {}

        # step 1: the speed (mid hip, horizontal: y-up's x and z) over the past window
        history.append((timestamp, point["8"][i][[0, 2]]))
        while history[0][0] < timestamp - SPEED_WINDOW_MS:
            history.popleft()
        window = (timestamp - history[0][0]) / 1000.0
        speed = np.linalg.norm(history[-1][1] - history[0][1]) / window if window > 0 else 0.0

        # step 2: the walking and running weights, the fist's moved at WEIGHT_RATE at most
        walking = float(np.clip(speed / walk_speed, 0.0, 1.0))
        running = float(np.clip((speed - walk_speed) / (run_speed - walk_speed), 0.0, 1.0))
        elapsed = max(timestamp - last, 0) / 1000.0
        fist_weight = _towards(fist_weight, running, elapsed)
        fist[i], last = fist_weight, timestamp

        # step 3: per hand, the arm's weight (shoulder -> wrist from the torso's down), the larger with the walking one
        down = point["8"][i] - point["1"][i]
        for hand, shoulder in HAND_SHOULDERS.items():
            arm = point[hand][i] - point[shoulder][i]
            angle = np.degrees(np.arccos(np.clip(arm @ down / np.linalg.norm(arm) / np.linalg.norm(down), -1.0, 1.0)))
            raised = float(np.clip((angle - ARM_DOWN_DEG) / (ARM_RAISED_DEG - ARM_DOWN_DEG), 0.0, 1.0))
            grouped_weight[hand] = _towards(grouped_weight.get(hand), max(raised, walking), elapsed)
            grouped[hand][i] = grouped_weight[hand]
    return grouped, fist


class _RacketGate:
    """data.hand_on_racket: one track's glitch rejection (datalab-skeleton's racket.GlitchGate)."""

    def __init__(self):
        self.accepted_grip_dist = np.inf   # nearest grip point to handle distance, last accepted frame
        self.frames_rejected = 0           # frames rejected (or without racket points) in a row

    def accept(self, rms, grip_dist, first):
        nearest_grip = min(grip_dist.values()) if grip_dist else np.inf
        jumped_off_hand = (bool(grip_dist) and self.accepted_grip_dist < RACKET_NEAR_OUT
                           and nearest_grip - self.accepted_grip_dist > RACKET_LEAVE)
        glitch = rms > RACKET_RIGID or jumped_off_hand
        if first or not glitch or self.frames_rejected >= RACKET_MAX_REJECT:
            self.frames_rejected, self.accepted_grip_dist = 0, nearest_grip
            return True
        self.frames_rejected += 1
        return False


def _racket_swing(a, b):
    """Smallest rotation [3,3] taking the unit direction a to b (datalab-skeleton's racket.swing: opposite, a half turn)."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        n = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        n /= np.linalg.norm(n)
        return 2 * np.outer(n, n) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def _grip_distances(joints, butt, handle):
    """{hand: grip point to handle distance} (joints {json id: [3]}, the file's axes, NaN = missing): the middle of the
    hand's two points, else its wrist moved along the handle by WRIST_TO_GRIP (datalab-skeleton's racket.grips)."""
    out = {}
    for hand, points in HAND_POINTS.items():
        if all(np.isfinite(joints[jid]).all() for jid in points):
            grip, shift = np.mean([joints[jid] for jid in points], axis=0), 0.0
        elif np.isfinite(joints[hand]).all():
            grip, shift = joints[hand], WRIST_TO_GRIP
        else:
            continue
        butt_to_grip = grip - butt
        along = float(butt_to_grip @ handle)
        off_axis = np.linalg.norm(butt_to_grip - along * handle)
        out[hand] = float(np.hypot(off_axis, along - np.clip(along, 0.0, RACKET_HANDLE)))
    return out


def hand_on_racket(ts, points, racket, layout, up_axis, poses_path=HAND_POSES):
    """data.hand_on_racket: one track's ts [N] (ms, sorted), {json id: [N,3]} (the hands and their points: 7, 4, 25-28;
    the file's axes, up_axis) and racket [N,7,3] (200-206, the same axes; NaN = missing) -> ({hand point id: [N,3]} the
    hands' points turned onto the racket, the same axes; {hand: [N]} the grip weights), frame by frame as live."""
    with open(poses_path) as f:
        poses = json.load(f)
    if "fist_axis" not in poses or "grip" not in poses["poses"]:
        raise RuntimeError(f"data.hand_on_racket needs the racket's grip in {poses_path} (datalab-skeleton's tools/grip_to_hand_poses.py)")
    rest = _layout_rest(layout)
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    with_normal = lambda v: np.concatenate([v, np.cross(v[..., 0, :], v[..., 1, :])[..., None, :]], -2)
    rest_points = {hand: unit(with_normal(np.array([rest[jid] - rest[hand] for jid in ids]))) for hand, ids in HAND_POINTS.items()}
    rest_hand = {hand: _quat_matrices(poses["rest_global"][bone]) for hand, bone in HAND_BONES.items()}
    fist = {hand: np.array(poses["fist_axis"][bone], dtype=np.float64) for hand, bone in HAND_BONES.items()}
    template = RACKET_TEMPLATE - RACKET_TEMPLATE.mean(0)
    joints = {jid: np.array(points[jid], dtype=np.float64) for jid in ("7", "4", *HAND_POINTS["7"], *HAND_POINTS["4"])}
    y_up = {jid: _to_y_up(p, up_axis) for jid, p in joints.items()}
    racket = np.asarray(racket, dtype=np.float64)
    grip = {hand: np.zeros(len(ts)) for hand in HAND_POINTS}

    last = None
    for i in range(len(ts)):
        # step 0: a track's first frame, or a gap: start over
        timestamp = int(ts[i])
        if last is None or timestamp - last > GRIP_GAP_MS:
            holding, gate, first, weight, turn = set(), _RacketGate(), True, {}, {}
            last = timestamp
        elapsed, last = max(timestamp - last, 0) / 1000.0, timestamp

        # step 1: the holding hands (the racket's points, or the last decision)
        handle, accepted = None, False
        if not np.isfinite(racket[i]).all():
            gate.frames_rejected += 1
            if gate.frames_rejected > RACKET_MAX_REJECT:   # gone, not a dropout: let go
                holding = set()
        else:
            centred = racket[i] - racket[i].mean(0)
            rotation = _kabsch_batch(template, centred[None])[0]
            rms = float(np.sqrt(((template @ rotation.T - centred) ** 2).sum(1).mean()))
            grip_dist = _grip_distances({jid: p[i] for jid, p in joints.items()}, racket[i][0], rotation[:, 2])
            accepted = gate.accept(rms, grip_dist, first)
            if accepted:
                holding = {hand for hand, dist in grip_dist.items()
                           if dist < RACKET_NEAR or (hand in holding and dist < RACKET_NEAR_OUT)}
                first = False
            handle = _to_y_up(rotation[:, 2], up_axis)

        # step 2: per hand, its weight (at GRIP_RATE at most) and its turn (new while holding, else the last), y-up
        for hand, ids in HAND_POINTS.items():
            holds = hand in holding
            weight[hand] = _towards_at(weight.get(hand), 1.0 if holds else 0.0, elapsed, GRIP_RATE)
            grip[hand][i] = weight[hand]
            if not all(np.isfinite(y_up[jid][i]).all() for jid in (hand, *ids)):
                continue
            tracked = unit(with_normal(np.array([y_up[jid][i] - y_up[hand][i] for jid in ids])))
            hand_rotation = _kabsch_batch(rest_points[hand], tracked[None])[0] @ rest_hand[hand]
            if holds and accepted:
                axis = hand_rotation @ fist[hand]
                turn[hand] = hand_rotation.T @ _racket_swing(axis / np.linalg.norm(axis), handle) @ hand_rotation
            if weight[hand] <= 0.0 or hand not in turn:
                continue

            # step 3: the weighted turn on the hand's two points, about the wrist
            world = hand_rotation @ _turn_power(turn[hand][None], weight[hand])[0] @ hand_rotation.T
            for jid in ids:
                y_up[jid][i] = y_up[hand][i] + world @ (y_up[jid][i] - y_up[hand][i])
    return {jid: _from_y_up(y_up[jid], up_axis) for hand in HAND_POINTS for jid in HAND_POINTS[hand]}, grip


def finger_points(ts, points, layout, up_axis, poses_path=HAND_POSES, grip=None):
    """data.fingers: one track's ts [N] (ms, sorted) and {json id: [N,3]} (the file's axes, up_axis; FINGER_SOURCES
    needed: the reshaped input with data.reshape) -> {finger id: [N,3]} (the same axes), NaN where a source is missing.
    layout: get_layout's with the fingers (the hand points' rest directions, the rig's finger offsets and json neck).
    grip: data.hand_on_racket's {hand: [N]} grip weights (hand_on_racket): the pose blended towards the racket's grip."""
    with open(poses_path) as f:
        poses = json.load(f)
    point = {jid: _to_y_up(np.asarray(points[jid], dtype=np.float64), up_axis) for jid in FINGER_SOURCES}
    ok = np.all([np.isfinite(p).all(-1) for p in point.values()], axis=0)
    rest = _layout_rest(layout)
    parents = {jid: par for jid, _, par, *_ in layout}
    out = {jid: np.full((len(ts), 3), np.nan) for jid in FINGER_IDS}
    if not ok.any():
        return out

    # step 1: the weights; the poses per rotated finger bone, the walk's signs on the idle's; the rest rotations; the
    # scale (metres per rig unit: the rig's hips -> json neck at FINGER_TORSO)
    grouped, fist = _hand_weights(ts, point, ok, poses["speeds"]["walk"], poses["speeds"]["run"])
    quats = lambda name: np.array([poses["poses"][name][bone] for bone in FINGER_ROTATIONS.values()], dtype=np.float64)
    idle, run = quats("idle"), quats("run")
    walk = _aligned(quats("walk"), idle)
    rest_global = {bone: _quat_matrices(q) for bone, q in poses["rest_global"].items()}
    scale = FINGER_TORSO / np.linalg.norm(rest["1"] - rest["8"])
    fist = fist[ok][:, None, None]

    # step 2: per hand, its pose (idle -> walk by its grouped weight, then -> run by the fist weight), its turn from the
    # rest pose (rig axes -> y-up: the fit of its points' rest directions onto the tracked ones), then the finger joints
    # by forward kinematics from the wrist, each bone turned from the rest pose by rest_global[parent] local rest_global^T
    for hand, (_, fingers) in FINGER_JOINTS.items():
        blend = _slerp(idle[None], walk[None], grouped[hand][ok][:, None, None])
        blend = _slerp(blend, _aligned(run[None], blend), fist)
        if grip is not None:   # towards the racket's grip; 0: exactly the pose above
            share = grip[hand][ok][:, None, None]
            blend = np.where(share > 0.0, _slerp(blend, _aligned(quats("grip")[None], blend), share), blend)
        local = dict(zip(FINGER_ROTATIONS, np.moveaxis(_quat_matrices(blend), 1, 0)))
        rest_points = np.array([rest[jid] - rest[hand] for jid in HAND_POINTS[hand]])
        tracked = np.stack([point[jid][ok] - point[hand][ok] for jid in HAND_POINTS[hand]], 1)
        with_normal = lambda v: np.concatenate([v, np.cross(v[..., 0, :], v[..., 1, :])[..., None, :]], -2)
        unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
        turn = {hand: _kabsch_batch(unit(with_normal(rest_points)), unit(with_normal(tracked)))}
        position = {hand: point[hand][ok]}
        for ids in fingers.values():
            for jid in ids:
                parent = parents[jid]
                parent_bone = HAND_BONES[hand] if parent == hand else FINGER_BONES[parent]
                offset = rest[jid] - rest[parent]   # the rig's (_add_fingers)
                position[jid] = position[parent] + scale * np.einsum("nij,j->ni", turn[parent], offset)
                if jid in local:
                    bone = FINGER_BONES[jid]
                    turn[jid] = turn[parent] @ rest_global[parent_bone] @ local[jid] @ rest_global[bone].T
                out[jid][ok] = _from_y_up(position[jid], up_axis)
    return out


def load_positions_json(cfg, rig=None):
    """Returns a list of clips: ids, names, parents, rest_dirs, fold, positions [T,J,3] (y-up, meters),
    frametime. rig (load_rig): rest directions taken from that rig."""
    layout = get_layout(cfg, rig)
    data = json.load(open(cfg["json_path"]))

    # frames per player
    players = {}
    for t, frame in data.items():
        for player_id, joints in frame.items():
            players.setdefault(player_id, []).append((int(t), joints))
    if not players:
        raise RuntimeError(f"no skeletons in {cfg['json_path']}")
    player_id = cfg.get("track") or max(players, key=lambda k: len(players[k]))
    frames = sorted(players[str(player_id)], key=lambda x: x[0])
    logger.info(f"[json] track {player_id}: {len(frames)} frames ({len(players)} track(s) in file)")

    ids = sorted({k for _, j in frames for k in j})
    ts = np.array([t for t, _ in frames], dtype=np.int64)
    P = np.full((len(frames), len(ids), 3), np.nan)
    for i, (_, j) in enumerate(frames):
        for k, jid in enumerate(ids):
            if jid in j:
                P[i, k] = j[jid]
    return track_clips(ts, ids, P, cfg, layout)


def track_clips(ts, ids, P, cfg, layout, tag="", racket=None):
    """One track as arrays -> clips (see load_positions_json). ts [N] ms (sorted), ids [K] json
    joint ids, P [N,K,3] positions in the file's axes (NaN = joint missing from that frame).
    tag: inserted in the clip names (e.g. the track id when several tracks are loaded).
    racket: [N,7,3] the racket's points (the npz's "racket", the file's axes), for data.hand_on_racket."""
    ids = [str(i) for i in ids]
    P = np.asarray(P, dtype=np.float64)
    col = {jid: k for k, jid in enumerate(ids)}

    derived = set()
    for jid, src in DERIVED_JOINTS.items():
        if not all(s in col for s in src):
            continue
        if jid not in col:
            col[jid] = len(ids)
            ids = ids + [jid]
            P = np.concatenate([P, np.full_like(P[:, :1], np.nan)], axis=1)
        fill = np.isnan(P[:, col[jid]]).any(-1) & np.isfinite(P[:, [col[s] for s in src]]).all(axis=(1, 2))
        if fill.any():
            P[fill, col[jid]] = P[fill][:, [col[s] for s in src]].mean(axis=1)
            derived.add(jid)
    if derived:
        logger.info(f"[json] joints built from others where missing: {sorted(derived)}")

    # data.hand_on_racket: first, the hands holding the racket turned onto it, their grip weights for the fingers
    grip = None
    if cfg.get("hand_on_racket"):
        if not set(FINGER_IDS) <= {jid for jid, *_ in layout}:
            raise RuntimeError("data.hand_on_racket needs data.fingers (the fingers grip the racket)")
        if racket is None:
            raise RuntimeError("data.hand_on_racket needs the tracks' racket points (re-extract with preprocess/malt_to_positions.py)")
        turned, grip = hand_on_racket(ts, {jid: P[:, col[jid]] for jid in ("7", "4", *HAND_POINTS["7"], *HAND_POINTS["4"])},
                                      racket, layout, cfg.get("up_axis", "z"))
        for jid, points in turned.items():
            P[:, col[jid]] = points
        logger.info(f"[json] hands on the racket: held on {int(sum((g > 0).sum() for g in grip.values()))} hand frames")

    # spine joints (SPINE_IDS): the straight input in P; with data.spine_target = "curved" the curved
    # ones in T, the loss's target (the input elsewhere; the straight ones where the hips are missing)
    T = None
    layout_ids = {jid for jid, *_ in layout}
    if set(SPINE_IDS) <= layout_ids and all(jid in col for jid in SPINE_SOURCES):
        if not cfg.get("rig_bvh"):
            raise RuntimeError("spine joints in the layout: data.rig_bvh is needed (their rest offsets)")
        up_axis = cfg.get("up_axis", "z")
        y_up = lambda jid: _to_y_up(P[:, col[jid]], up_axis)
        rest = _spine_rest(layout)
        straight = spine_straight(y_up("8"), y_up("1"), rest)
        for jid in SPINE_IDS:
            if jid not in col:
                col[jid] = len(ids)
                ids = ids + [jid]
                P = np.concatenate([P, np.full_like(P[:, :1], np.nan)], axis=1)
        for jid, points in zip(SPINE_IDS, straight):
            P[:, col[jid]] = _from_y_up(points, up_axis)
        spine_target = cfg.get("spine_target", "straight")
        if spine_target == "curved" and all(jid in col for jid in SPINE_FACING):
            T = P.copy()
            curved = spine_curved(y_up("8"), y_up("1"), y_up("9"), y_up("12"), rest)
            for jid, points in zip(SPINE_IDS, curved):
                points = _from_y_up(points, up_axis)
                ok = np.isfinite(points).all(-1)
                T[ok, col[jid]] = points[ok]
        elif spine_target not in ("straight", "curved", "ik_fit"):   # ik_fit: the targets from the cache (data/ik_fit.py)
            raise ValueError(f"data.spine_target must be 'straight', 'curved' or 'ik_fit', got {spine_target!r}")
        logger.info(f"[json] spine joints {list(SPINE_IDS)} on the hips -> neck line, target {spine_target}")

    # collarbone joints (CLAVICLE_IDS): from the neck, shoulders and mid hip (NaN where one is missing)
    if set(CLAVICLE_IDS) <= layout_ids and all(jid in col for jid in CLAVICLE_SOURCES):
        if not cfg.get("rig_bvh"):
            raise RuntimeError("collarbone joints in the layout: data.rig_bvh is needed (their rest offsets)")
        if not set(SPINE_IDS) <= set(col):
            raise RuntimeError("collarbone joints in the layout need the spine joints (they hang from Spine2)")
        if cfg.get("reshape"):   # on the straight Spine2 -> shoulder line, reshaped below
            points = clavicle_line_points(P[:, col["33"]], P[:, col["2"]], P[:, col["5"]], layout)
        else:
            points = clavicle_points(*(P[:, col[jid]] for jid in CLAVICLE_SOURCES), layout)
        for jid in CLAVICLE_IDS:
            if jid not in col:
                col[jid] = len(ids)
                ids = ids + [jid]
                P = np.concatenate([P, np.full_like(P[:, :1], np.nan)], axis=1)
                if T is not None:
                    T = np.concatenate([T, np.full_like(T[:, :1], np.nan)], axis=1)
            P[:, col[jid]] = points[jid]
            if T is not None:
                T[:, col[jid]] = points[jid]
        logger.info(f"[json] collarbone joints {list(CLAVICLE_IDS)} from the neck, shoulders and mid hip")

    # data.reshape: the input reshaped to the rig's shape; the target is the reshaped input except
    # the spine joints (curved) and the collarbone joints (carried by the target's Spine2), both
    # built per clip in build_sample (they need the clip's bone lengths): here the reshaped input
    if cfg.get("reshape"):
        needed = ("8", "1", *HIP_SIDES, *SHOULDER_SIDES, *SPINE_IDS, *CLAVICLE_IDS)
        if not (set(SPINE_IDS) | set(CLAVICLE_IDS)) <= layout_ids or not all(jid in col for jid in needed):
            raise RuntimeError(f"data.reshape needs the spine and collarbone joints and {list(needed)}")
        reshaped = reshape({jid: P[:, k] for jid, k in col.items()}, layout, cfg)
        for jid, k in col.items():
            P[:, k] = reshaped[jid]
        if cfg.get("neck_bones"):   # Neck1 / Neck2 on the reshaped Spine2, neck and head center (neck_bone_points)
            if not all(jid in col for jid in NECK_SOURCES) or not set(NECK_IDS) <= layout_ids:
                raise RuntimeError(f"data.neck_bones needs {list(NECK_SOURCES)} (and get_layout's neck bones)")
            bones, move = neck_bone_points({jid: P[:, k] for jid, k in col.items()}, layout)
            for jid in NECK_IDS:
                if jid not in col:
                    col[jid] = len(ids)
                    ids = ids + [jid]
                    P = np.concatenate([P, np.full_like(P[:, :1], np.nan)], axis=1)
                P[:, col[jid]] = bones[jid]
            for jid in ("35", *FACE_IDS):
                if jid in col:
                    P[:, col[jid]] = P[:, col[jid]] + move
        T = P.copy()
        logger.info("[json] reshaped to the rig's shape (hips, shoulders, collarbones, spine"
                    f"{', shoulders by lean' if cfg.get('reshape_shoulders') else ''}{', head on the chest' if cfg.get('reshape_head') else ''}"
                    f"{', neck bones' if cfg.get('neck_bones') else ''}); "
                    "spine and collarbone targets per clip (build_sample)")

    # data.fingers: the finger joints on each hand (finger_points; after the reshaping), the target's the same
    if set(FINGER_IDS) <= layout_ids:
        if not all(jid in col for jid in FINGER_SOURCES):
            raise RuntimeError(f"data.fingers needs {list(FINGER_SOURCES)}")
        fingers = finger_points(ts, {jid: P[:, col[jid]] for jid in FINGER_SOURCES}, layout, cfg.get("up_axis", "z"), grip=grip)
        for jid in FINGER_IDS:
            if jid not in col:
                col[jid] = len(ids)
                ids = ids + [jid]
                P = np.concatenate([P, np.full_like(P[:, :1], np.nan)], axis=1)
                if T is not None:
                    T = np.concatenate([T, np.full_like(T[:, :1], np.nan)], axis=1)
            P[:, col[jid]] = fingers[jid]
            if T is not None:
                T[:, col[jid]] = fingers[jid]
        logger.info(f"[json] finger joints on the hands ({len(FINGER_IDS)}, hand poses {os.path.basename(HAND_POSES)})")

    # keep layout joints present in every frame; re-parent across dropped joints
    present = {jid for jid in ids if np.isfinite(P[:, col[jid]]).all()}
    joint_ids = cfg.get("joint_ids")   # sport name or list of ids: other joints are dropped like missing ones
    if joint_ids:
        present &= set(SPORT_JOINT_IDS[joint_ids] if isinstance(joint_ids, str) else map(str, joint_ids))
    by_id = {jid: (name, par, d, f) for jid, name, par, d, f in layout}
    kept = [jid for jid, *_ in layout if jid in present]
    if not kept or kept[0] != layout[0][0]:
        raise RuntimeError(f"root joint '{layout[0][0]}' is not present in every frame")
    dropped = [jid for jid, *_ in layout if jid not in present]
    if dropped:
        logger.info(f"[json] joints missing from some frames, dropped: {[by_id[j][0] for j in dropped]}")

    def kept_parent(jid):
        p = by_id[jid][1]
        if p is not None and p not in kept and DROPPED_PARENT.get(jid) in kept:
            p = DROPPED_PARENT[jid]
        while p is not None and p not in kept:
            p = by_id[p][1]
        return p

    names = [by_id[j][0] for j in kept]
    parents = np.array([-1 if kept_parent(j) is None else kept.index(kept_parent(j)) for j in kept])
    rest_dirs = [by_id[j][2] for j in kept]
    fold = [by_id[j][3] for j in kept]

    P = _to_y_up(P[:, [col[k] for k in kept]], cfg.get("up_axis", "z"))
    if T is not None:
        T = _to_y_up(T[:, [col[k] for k in kept]], cfg.get("up_axis", "z"))

    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 40.0
    runs = _split_runs(ts, max_gap=1.5 * dt)
    if cfg.get("drop_bad_frames", False):   # bad frames split runs like gaps
        bad = _bad_frames(P, parents)
        runs = [r for run in runs for r in _split_at(run, bad)]
        logger.info(f"[json] {int(bad.sum())} bad frame(s) dropped (collapsed / exploded bones)")
    stride = cfg.get("frame_stride", 1)   # keep every n-th frame (e.g. 2: 50 fps stream -> 25 fps)
    clips = []
    for k, run in enumerate(runs):
        if len(run) < cfg.get("min_frames", 16):
            continue
        run = run[::stride]
        #clip_P = _yaw_to_face_z(P[run], names, min(_ref_frame(cfg), len(run) - 1))
        clips.append({
            "rel": f"{cfg.get('species', 'json')}#{tag}run{k}_{ts[run[0]]}",
            "ids": kept,
            "names": names,
            "parents": parents,
            "rest_dirs": rest_dirs,
            "fold": fold,
            #"positions": clip_P,
            "positions": P[run],
            "targets": None if T is None else T[run],   # the loss's target positions (curved spine), None: the positions
            "layout": layout,   # data.reshape: build_sample's spine and collarbone targets (the rig's rest)
            "frametime": stride * dt / 1000.0,
        })
    logger.info(f"[json] {len(clips)} continuous clip(s) of >= {cfg.get('min_frames', 16)} frames, "
                f"{len(names)} joints, {1000.0 / dt:.1f} fps" + (f", every {stride} frames kept" if stride > 1 else ""))
    return clips


def reshape_targets(target, ids, lengths, layout, cfg):
    """[T,J,3] a reshaped clip's target (y-up, the reshaped input, track_clips) with its spine and
    collarbone joints at the clip's bone lengths [J] (build_sample's, measured on the input):
    data.spine_target = "curved": the spine joints from spine_fixed (the rest chain at those
    lengths, bent to span the tracked mid hip -> neck), else the input's; the collarbone joints
    carried by the target's Spine2 (clavicle_targets). The bones then all have the skeleton's
    lengths: the target is reachable (spine_fixed's out-of-reach frames apart)."""
    at = {jid: k for k, jid in enumerate(ids)}
    target = target.copy()
    if cfg.get("spine_target", "straight") == "curved":
        chain = [at[jid] for jid in (*SPINE_IDS, "1")]
        spine, _, out_of_reach = spine_fixed(target[:, at["8"]], target[:, at["1"]], target[:, at["9"]], target[:, at["12"]],
                                             _spine_rest(layout), lengths[chain])
        for jid, points in zip(SPINE_IDS, spine):
            target[:, at[jid]] = points
        if out_of_reach.any():
            logger.debug(f"[json] spine target: {out_of_reach.mean():.1%} of the frames out of reach (resized)")
    clavicles = clavicle_targets(target[:, at["33"]], target[:, at["1"]], target[:, at["2"]], target[:, at["5"]], layout,
                                 {jid: float(lengths[at[jid]]) for jid in CLAVICLE_IDS})
    for jid, points in clavicles.items():
        target[:, at[jid]] = points
    return target


def clip_lengths(P, parents, ids, cfg):
    """[J] a clip's bone lengths (its skeleton, build_sample's): medians over its frames P [T,J,3]
    (y-up), the upright ones with data.reshape (upright_frames)."""
    upright = upright_frames(P[:, ids.index("1")] - P[:, 0], cfg) if "1" in ids and ids[0] == "8" else np.ones(len(P), dtype=bool)
    lengths = np.zeros(P.shape[1])
    for j in range(1, P.shape[1]):
        lengths[j] = np.median(np.linalg.norm(P[upright, j] - P[upright, parents[j]], axis=1))
    return lengths


def tracking_tpose(layout, cfg):
    """{json id: [3]} (y-up, the rig's axes and scale, mid hip at 0) the tracking's T-pose as the
    loss's target has it (data.own_rest): the mid hip and json neck the rig's, the hips around the
    mid hip and the shoulders around the neck as measured (TRACKED_HIPS / TRACKED_SHOULDERS, in the
    rig's T-pose frame, reshape_offsets' step 1), the spine and collarbone joints through the same
    rules as the target (track_clips: spine_curved or spine_straight, clavicle_points), every other
    joint at the rig's offset from its parent (a limb has no shape of its own to measure)."""
    rest = _layout_rest(layout)

    # step 1: the rig's T-pose frame, as reshape_offsets
    length = np.linalg.norm(rest["1"] - rest["8"])
    up = (rest["1"] - rest["8"]) / length
    axes = _part_frame(up[None], np.array([[1.0, 0.0, 0.0]]))[0]   # rows (left, up, forward)

    # step 2: the measured hips and shoulders
    fixed = {"8": rest["8"], "1": rest["1"]}
    for sides, (height, ahead, half_width), origin in ((HIP_SIDES, TRACKED_HIPS, "8"), (SHOULDER_SIDES, TRACKED_SHOULDERS, "1")):
        for jid, side in sides.items():
            fixed[jid] = rest[origin] + length * axes.T @ np.array([side * half_width, height, ahead])

    # step 3: the spine and collarbone joints from them, as the target's (one-frame arrays)
    layout_ids = {jid for jid, *_ in layout}
    frame = lambda jid: fixed[jid][None]
    if set(SPINE_IDS) <= layout_ids:
        spine_target = cfg.get("spine_target", "straight")
        if spine_target == "curved":
            spine = spine_curved(frame("8"), frame("1"), frame("9"), frame("12"), _spine_rest(layout))
        elif spine_target == "straight":
            spine = spine_straight(frame("8"), frame("1"), _spine_rest(layout))
        else:
            raise ValueError(f"data.own_rest needs data.spine_target 'curved' or 'straight', got {spine_target!r}")
        fixed.update({jid: points[0] for jid, points in zip(SPINE_IDS, spine)})
    if set(CLAVICLE_IDS) <= layout_ids:
        fixed.update({jid: points[0] for jid, points in clavicle_points(*(frame(jid) for jid in CLAVICLE_SOURCES), layout).items()})

    # step 4: the other joints hang from their parent at the rig's offset (parents come first)
    pose = {}
    for jid, _, par, _, _ in layout:
        pose[jid] = fixed[jid] if jid in fixed else pose[par] + (rest[jid] - rest[par])
    return pose


def tracking_rest_dirs(clip, cfg):
    """[J,3] unit rest directions of a clip's bones (its kept joints and parents; root: 0) on the
    tracking's T-pose (tracking_tpose), for data.own_rest (utils/loss.own_rest_direction_error)."""
    if cfg.get("reshape"):
        raise RuntimeError("data.own_rest and data.reshape exclude each other (option C vs option E)")
    pose = tracking_tpose(clip["layout"], cfg)
    ids, parents = clip["ids"], clip["parents"]
    dirs = np.zeros((len(ids), 3))
    for j in range(1, len(ids)):
        bone = pose[ids[j]] - pose[ids[parents[j]]]
        dirs[j] = bone / np.linalg.norm(bone)
    return dirs.astype(np.float32)


def build_sample(clip, cfg, t5_embed):
    """Same fields as AnySpeciesPoseDataset._getitem_impl (test mode, whole clip).
    Returns (sample, rest offsets [J,3] in meters)."""
    names, parents, P = clip["names"], clip["parents"], clip["positions"]
    T, J, _ = P.shape
    r = min(_ref_frame(cfg), T - 1)
    pos_rel = P - P[:, :1]

    ids = clip.get("ids") or []
    lengths = clip_lengths(P, parents, ids, cfg)
    have_dirs = all(d is not None for d in clip["rest_dirs"][1:])
    offsets = np.zeros((J, 3))
    if have_dirs:
        # neutral T-pose rig with the data's bone lengths; reference frame solved against it
        for j in range(1, J):
            d = np.asarray(clip["rest_dirs"][j], dtype=np.float64)
            offsets[j] = d / np.linalg.norm(d) * lengths[j]
        ref_rot = solve_frame_rotations(offsets, parents, pos_rel[r], clip.get("fold"))
    else:
        logger.warning("layout has no T-pose directions: using the reference frame as the rest pose "
                       "(measured ~3x worse; add a 4th field [dx, dy, dz] per joint to the layout)")
        for j in range(1, J):
            offsets[j] = P[r, j] - P[r, parents[j]]
        ref_rot = np.broadcast_to(IDENTITY_6D, (J, 6)).copy()

    # loader normalization: position / global_scale with global_scale = max|position|; the npz
    # position is the BVH position times 1/E (E = character bbox extent) while offset_a is the raw
    # BVH offset / global_scale, so offsets end up E times larger than positions. Reproduce that,
    # with E = bbox extent of the rest-pose joints (no mesh here).
    rest_glob = np.zeros((J, 3))
    for j in range(1, J):
        rest_glob[j] = rest_glob[parents[j]] + offsets[j]
    M = float(np.abs(pos_rel).max())
    E = float(np.ptp(rest_glob, axis=0).max())
    gscale = M / E
    position = (pos_rel / M).astype(np.float32)
    offset_a = (offsets / M * E).astype(np.float32)
    # the loss's target (curved spine): normalized like the positions, same root (the mid hip)
    # (data.spine_target = "ik_fit": the fitted positions as they are, data/ik_fit.py). With
    # data.ik_fit_target_on_input_hips, each frame's fitted skeleton moved so that its mid hip is the
    # input's: data.ik_fit_free_hips' shift taken back out. The model's skeleton starts at the input's
    # mid hip (no root translation, live too), so a target off it is out of reach: the model bent the
    # lower back to get the spine and legs there (datalab-skeleton's LOCAL.md, pose2rot_v3.3.3);
    # the spine's and legs' shapes stay the fit's, the feet move by the shift.
    target = clip.get("targets")
    if cfg.get("reshape") and target is not None and cfg.get("spine_target") != "ik_fit":
        target = reshape_targets(target, ids, lengths, clip["layout"], cfg)
    if target is not None and cfg.get("spine_target") == "ik_fit" and cfg.get("ik_fit_target_on_input_hips"):
        target = target - target[:, :1] + P[:, :1]
    target_position = position if target is None else ((target - P[:, :1]) / M).astype(np.float32)

    edge_rel, topo_rel = create_topology_edge_relations(parents, max_path_len=5)
    static_rot = np.zeros(J, dtype=np.bool_)
    if cfg.get("static_leaves", True):   # no child → rotation unobservable from positions: keep the reference
        static_rot[[j for j in range(J) if j not in set(parents.tolist())]] = True
    static_pos = np.zeros(J, dtype=np.bool_)
    static_pos[0] = True

    rot = np.broadcast_to(ref_rot, (T, J, 6)).copy()   # placeholder, NOT ground truth
    ref_pos = position[r]
    # like BVHReader: rig arrays come padded to MAX_JOINTS (zero offsets, parent -2)
    parent_pad = np.full(MAX_JOINTS, -2, dtype=np.int64)
    parent_pad[:J] = parents
    offset_pad = np.zeros((MAX_JOINTS, 3), dtype=np.float32)
    offset_pad[:J] = offset_a
    return {
        "rel": clip["rel"], "species": cfg.get("species", "json"),
        "F": T, "J": J, "W": T, "global_scale": np.float32(gscale),
        "position": position, "ref_position": ref_pos, "target_position": target_position,
        "graph_hop": topo_rel.astype(np.int64), "graph_edge": edge_rel.astype(np.int64),
        "joint_t5embed": t5_embed([auto_clean(n) for n in names]).astype(np.float32),
        "static_rot_joint_mask": static_rot, "static_pos_joint_mask": static_pos,
        "memory_pose": ref_pos[None], "memory_rot6d": ref_rot[None],
        "rot6d_a": rot, "ref_rot6d_a": ref_rot,
        "parent_a": parent_pad[None], "offset_a": offset_pad[None],
        "image_embed": np.zeros((T, 1, 1), dtype=np.float32), "ref_image_embed": np.zeros((1, 1), dtype=np.float32),
    }, offsets


def make_embedder(cfg):
    return make_t5_encoder(cfg.get("t5_model", "t5-base"))
