# pose2rot on positions-only tracking data (JSON)

Runs the released `pose2rot` on joint positions from a tracking export, with no rig and no
rotations, and predicts the joint rotations. Commands are for **cmd**, from the repo root,
with the `.venv` activated.

## Input format

```
{ "<timestamp_ms>": { "<track_id>": { "<joint_id>": [x, y, z], ... }, ... }, ... }
```

Joint ids follow OpenPose BODY_25 (0 nose, 1 neck, 2–4 right arm, 5–7 left arm, 8 mid-hip,
9–11 right leg, 12–14 left leg, 15–18 eyes/ears, 19/22 big toes) plus `35` (head center)
and the tennis hand points `25`/`26` (left hand, thumb / pinky side) and `27`/`28` (right hand).
When `35` is missing (tennis) it is built as the midpoint of the ears.
The layout (names, hierarchy, T-pose bone directions) is defined in [`data/positions_json.py`](../../data/positions_json.py)
(`BODY25_LAYOUT`). A custom layout can be given in the config as a list of
`[id, name, parent_id, [dx, dy, dz], [fold dx, dy, dz]]` (the last two optional). Joints missing from the data are dropped and their children are attached
to the nearest remaining parent, so files with fewer joints work too.

## 1. Sample a test clip from a big file

A full export can be hundreds of MB and hours long. Cut a short gap-free clip out of it:

```bat
python preprocess/sample_positions_json.py --input "C:\path\to\skeletons.json" --output examples/positions_json/soccer_clip.json
```

The clip is written in the same format, with one track only. Options:

| Option | Default | |
|---|---|---|
| `--frames` | `300` | clip length (300 = 12 s at 25 fps) |
| `--seed` | `42` | which random clip is picked; same seed → same clip |
| `--start_ms` | random | take the clip starting at this timestamp instead |
| `--track` | most frames | track id, if the file has several people |
| `--max_gap_ms` | median step + 1 ms | a larger step between frames counts as a gap |

`soccer_clip.json` in this folder was made with the defaults from
`datalab-skeleton/data/positions/soccer/skeletons.json` (frames 1748184319840 … 1748184331800 ms).
It is tracking data: don't commit it if that data is private.

## 2. Run pose2rot

```bat
python -m inference.pose2rot --config configs/inference/inference_pose2rot_from_pos.yaml
```

The settings are in [`inference_pose2rot_pos.yaml`](../../configs/inference/inference_pose2rot_from_pos.yaml) (`data.json_path`,
`data.track`, `data.up_axis`, …). A long file works as well: gaps split it into separate
clips, and long clips are processed in chunks.

## Output

In `outputs/positions_json_pose2rot/<species>#run<k>_<start_ms>/`:

| File | |
|---|---|
| `pred.bvh` | predicted rotations, at the data's frame rate, with the root's path |
| `pred_rot6d.npy` | predicted rotations, `[frames, joints, 6]` |
| `pred_positions.npy`, `input_positions.npy` | skeleton rebuilt from the predicted rotations, and the input (root-relative, meters, Y-up) |
| `<species>__pose_compare.mp4` | blue: rebuilt skeleton; red (labeled "GT"): input positions. `output.video_mode: prediction` shows blue only |

There are no ground-truth rotations, so no metrics. The log prints how far the rebuilt
skeleton is from the input, in cm. That checks the motion, not the rotations.

## How it works, and limits

The model needs a rig (rest pose) and one reference frame with known rotations. The data
has neither, so they are built:

- **Rig:** a neutral T-pose, with a direction per bone stored in the layout and the bone
  lengths measured in the data (median over the clip). Z-up is converted to Y-up
  (`data.up_axis`) and the clip is turned to face +Z at the reference frame.
- **Reference frame** (`data.ref_frame`, default 0): its rotations relative to that T-pose
  are computed from its positions. This is done for that one frame only; every other frame
  is predicted by the model.
- **Twist** (rotation around a bone's own axis) can't be seen in positions. For the reference
  frame, upper arms and thighs get the twist that makes elbows and knees bend around their
  natural hinge (the optional 5th layout field); other bones get the smallest rotation.
- Joints without a child (hands, toes, face points) have nothing that shows their rotation.
  With `data.static_leaves: true` they keep the reference rotation instead of a guess.

Why the T-pose: using a frame of the motion itself as the rest pose (the first version of this
code) was much worse, because the model was trained on T/A-pose rigs. Measured as the distance
between the rebuilt skeleton and the input (mean over joints and frames):

| | frame as rest | T-pose + computed reference | + hinge twist |
|---|---|---|---|
| `soccer_clip.json` (22 joints) | 12.6 cm | 7.8 cm | **6.0 cm** (hands 9.2 cm) |
| Mixamo walk, 73 joints, as JSON | 24.3 cm | 8.5 cm | – |
| Mixamo walk via the normal npz path, for comparison | | 8.0 cm | |

A layout without T-pose directions still works, using the reference frame as the rest pose,
with a warning.

## Fine-tuning on positions only

There are no ground-truth rotations in tracking data, so the fine-tuning loss is on positions:
the skeleton rebuilt (FK) from the predicted rotations vs the input positions, in cm, plus
their velocities (`utils/loss.py` `compute_position_loss`). The best checkpoint is the lowest
test `mpjpe_cm`. Rig, reference frame and normalization are built as for inference above.

1. Stream → one npz per track (`ts`, `joint_ids`, `positions` in meters, z-up):

```bat
python -m preprocess.malt_to_positions --url https://internal-immersiv-source.buckets.immersiv.cloud/Replay/<replay id>/raw-position/stream.malt --out_dir datasets/tennis_positions
```

2. Train ([`train_pose2rot_positions.yaml`](../../configs/train/train_pose2rot_positions.yaml), `data.source: positions`):

```bat
python -m train.pose2rot --config configs/train/train_pose2rot_positions.yaml
```

Test set: the last `data.test_fraction` of each track's time span. Frames where the stream has
only the centroid are dropped (gaps). `data.frame_stride: 2` turns the 50 fps stream into 25 fps:
set the same `data.frame_stride` in the inference config.
