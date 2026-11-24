# Testing pose2rot on a Mixamo character (Windows)

How a Mixamo avatar was taken through the custom-rig preprocessing and tested with the
released `pose2rot` weights, on Windows. This covers **pose2rot only** (joint positions →
joint rotations). No video, no rendering. It follows [`README.md`](README.md), but several
steps behave differently with a Mixamo rig, and those are listed here.

Result on the example avatar (73 bones, Mixamo walk cycle, 22 frames): **mean rotation
error 9.3°** with the released weights.

---

## What you need

| | |
|---|---|
| Character FBX | the avatar with mesh + skeleton, e.g. `avatar.fbx` |
| Motion FBX | one Mixamo animation on that avatar (see below) |
| Blender | 4.x; this was done with 4.5 |
| Python env | the repo's `.venv`, plus `sentencepiece` (`python -m pip install sentencepiece`) |
| Git for Windows | the preprocessing scripts are bash scripts; they are started from cmd with Git's `bash.exe` |

**Getting the motion from Mixamo:** upload `avatar.fbx` at mixamo.com, pick an animation, and
download with Format *FBX Binary*, Skin *Without Skin*, 30 fps, no keyframe reduction. Check
that the bone names in the download match the avatar's (Mixamo can rename them to
`mixamorig:...`; in this case it kept them).

**Layout:** one folder holding the character's FBX files; the folder name (`avatar_name`
below) is the character name used everywhere afterwards. The shortest filename is taken as
the character, the others as motions:

```
examples/custom_rig/folder_name/avatar.fbx
examples/custom_rig/folder_name/avatar_Walking.fbx
```

The pipeline copies this folder to `zoo/_input/avatar_name/` and works on the copy, so your
folder is left untouched.

## Steps

Run these in **cmd**, from the repo root, with the `.venv` activated (prompt starts with
`(.venv)`). Everything stays in the same cmd window: the `set` values only last for that window.

1. Set the tools. Use forward slashes in `BLENDER`; `PYTHON=python` picks the `.venv` Python
   because the venv is active:

   ```bat
   set "BLENDER=C:/Program Files/Blender Foundation/Blender 4.5/blender.exe"
   set "PYTHON=python"
   set "PYTHONIOENCODING=utf-8"
   ```

2. Give the facing direction yourself (see "Facing direction" below). `[0,0,1]` = the
   character faces +Z:

   ```bat
   mkdir examples\custom_rig\align_ref\avatar_name
   python -c "import numpy as np; np.save('examples/custom_rig/align_ref/folder_name/front.npy', np.array([0.,0.,1.]))"
   ```

3. Choose the stages: 1 and 3–8, **skipping stage 2 (`fix_fbx`)**, where the files are, and
   the 4 facing directions to generate per motion (instead of 12; stage 7 needs these four):

   ```bat
   set "STAGES=move_fbx,extract_char,align_faces,rotate_bvh,extract_pose,species_info,scale_cache"
   set "DATA_ROOT=examples/custom_rig/folder_name"
   set "ALIGN_REF_DIR=examples/custom_rig/align_ref"
   set "BVH_ANGLES=0,90,180,270"
   ```

   Without `BVH_ANGLES`, stage 5 makes 12 versions of each motion (`y0` … `y315`).

4. Run the pipeline with Git's bash (not plain `bash`, which may start WSL instead):

   ```bat
   "C:\Program Files\Git\bin\bash.exe" preprocess/run_pipeline.sh
   ```

   If Git is installed elsewhere, `where git` shows its folder; `bash.exe` is in its `bin`
   subfolder. I ran these stages one at a time from Git Bash to check each output; started
   from cmd like this, it runs the same stages in the same order, but I have not run it this
   way. Everything is written to `./zoo/`. Stage 7 downloads `t5-base` (~900 MB) the first time.

5. Test:

   Set `data.species` in configs/inference/inference_pose2rot_from_rot.yaml to your avatar_name. Per-clip errors are printed;
   predicted/ground-truth BVH files and `*_bvh_compare.mp4` videos (prediction blue, truth
   red) go to `outputs/custom_rig_pose2rot/`.

   ```bat
   python -m inference.pose2rot --config configs/inference/inference_pose2rot_from_rot.yaml
   ```


`examples/custom_rig/run.sh` is not used: it always runs stage 2 and the rendering stages,
and refuses to start without an input video.

---

## What was different with a Mixamo rig

### Stage 2 (`fix_fbx`) deletes the whole motion skeleton

The stage removes leaf bones that have no skin weights (meant for 3ds Max Biped `*Nub`
bones). A Mixamo "Without Skin" download keeps the mesh objects but with 0 vertices, so
*no* bone in the motion file has weights, and the cleanup deleted all 73 bones. The
character file only lost its 13 end bones, and the stage failed with:

```
RuntimeError: Cleanup signature mismatch: actual=12,13 expected=50,73
```

Skipping the stage is the documented alternative. The end bones (`HeadTop_End`, finger tips,
`*Toe_End`) stay as joints, which is harmless (73 joints, limit 150).

### Facing direction is guessed wrong

Stage 4 guessed `front ≈ [0, 1, 0]`, which is *up* for this skeleton (the hips are at
Y ≈ 0.98). The method assumes a horizontal, animal-like body. It did not fail, so the run
would have continued with the character lying on its back. The rig actually faces +Z: the
toe bones point to +Z in `rest.bvh` (`LeftToeBase` offset z ≈ +0.1). Hence step 2 above.

To check: `zoo/characters_face_zplus/<rig>/front.npy` should be the real front, and
`rest.bvh` should look the same before and after alignment when that front is `[0,0,1]`.

### Units: the skeleton is shrunk 100×

`extract_character_from_fbx.py` multiplies by 0.01, assuming centimeters (Truebones). A
Mixamo avatar is already in meters, so the skeleton ends up 100× too small (hips at
0.0098, `global_scale` ≈ 0.005 instead of ~0.5 for the zoo species, video axes ±0.005).

For pose2rot this cancels out: positions and the rest pose are divided by `global_scale`,
and the static-joint detection was checked to be unaffected (only `Hips` is position-static,
as expected). It would matter for mesh rendering, which is not covered here.

### Joint names lose their digits

`Spine`, `Spine1` and `Spine2` all become "Spine" for the T5 name embedding (also `Neck*`,
`*ForeArm1/2`). See "Joint names" in [`README.md`](README.md) for the mapping file if this
matters.

---

## Re-running after changes

Replacing an FBX (even with the same file name) and re-running the pipeline is enough:

- Stage 4 skips a character or motion only if its aligned output is newer than its input,
  so re-exported files are aligned again. Stages 5–8 always rewrite their outputs.
- The test's clip list (`zoo/cache/*_items_cache.json`) is keyed on the data files' names,
  dates and sizes, so it is rebuilt when they change.

Deleting a motion FBX does not delete what was built from it: remove its files from `zoo/`
by hand (`zoo\motions`, `zoo\motions_face_zplus`, `zoo\bvh`, `zoo\bvh_pose`), or start
clean with `rmdir /s /q zoo` and re-run all stages.

## Limits of this test

- The 12 results of the first run were one 22-frame walk rotated 12 ways (`y0` … `y315`; with
  `BVH_ANGLES` it is 4), so it is effectively one test. The model also gets frame 0 of the same clip as its reference.
- The released model was trained on animals and objects, no humans, so this is a real
  "unseen" case.

## Code this relies on

These changes to the repo were needed along the way:

| File | Change |
|---|---|
| `inference/pose2rot.py` + `configs/inference/inference_pose2rot.yaml` | new: evaluates pose2rot on whole clips, loads the `pos2rot` half of the released checkpoint, writes BVH + compare videos; `data.species` picks one species; long clips run in overlapping chunks (`data.chunk_size`, default 128) with results equal to a single pass, so clips are no longer cut at 301 frames |
| `data/loader_v2.py` | `use_image` option (pose2rot doesn't need image features); Windows `\` path fix; numpy 2.x fix in `_npz_shape` (private `_read_array_header` removed); cache key includes species filter + split |
| `utils/visualization.py` | `plot_bvh_compare` was missing two imports |
| `utils/rotation.py` | `rot6d_to_rotmat_tensor` built the matrix from columns instead of rows, i.e. the inverse rotation. Skeletons in the compare videos were wrong (arms raised on the jog) and so was `fk_l1`. Angle metrics (`angle_l1` …) were not affected. |
| `preprocess/species_fps_memory.py` | import `bvh` from `utils`, not `preprocess` |
