"""Turn the CMU motion capture database (ASF/AMC + C3D) into a pose2rot training set.

Output (the layout data/loader_v2.AnySpeciesPoseDataset reads):

    <out_root>/
    ├── motions/CMU#<trial>_c<k>.bvh   # converted clips, 30 fps, meters, Y up, rest pose faces +Z
    ├── bvh/CMU#<trial>_c<k>/y*.bvh    # stage 5: yaw views (rotate_bvh_parallel)
    ├── bvh_pose/CMU#<trial>_c<k>/y*.npz  # stage 6: positions + rot6d (extract_bvh_pose)
    ├── species_info_dict.npy          # stage 7: topology + joint-name T5 embeddings (build_species_info)
    ├── cache/__mesh2pose1002_species_scale_cache.pkl   # stage 8 (build_scale_cache)
    └── split.json                     # held-out subjects, for split_json

All subjects share one skeleton topology, so they form one species (`CMU`); each clip keeps its
own subject's bone lengths, which the loader reads from the clip's BVH.

ASF/AMC -> BVH: every ASF bone becomes a BVH joint at the *start* of the bone, rotating the bone
(that is how the ASF motion matrices act, and siblings such as thorax -> neck / clavicles keep
their own rotations). Leaf bones get an extra end joint (HeadTop, LeftToeEnd, ...), so the
rotation of the head, toes, fingers and thumbs is visible in the joint positions.
38 joints in total.

Frame rate: AMC files do not store it, and CMU trials are 120 or 60 fps (mixed even within a
subject). It is read from the trial's C3D header; trials without a C3D use --default_fps.
Clips are resampled to --fps (default 30, what the released data uses) and split into chunks of
at most --max_frames, so a long clip does not count as a single sample per epoch.

Usage (repo root):
    python -m preprocess.prepare_cmu --cmu_root datasets/cmu --out_root datasets/cmu_pose2rot
    python -m preprocess.prepare_cmu ... --subjects 02,07,35 --stages convert   # quick test
"""

import argparse
import glob
import json
import os
import random
import struct
import subprocess
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils import bvh as BVH
from utils import animation
from utils.transforms3d import matrix_to_euler_angles


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
STAGES = ['convert', 'rotate_bvh', 'extract_pose', 'species_info', 'scale_cache']

# ASF unit -> meters: CMU files declare `length 0.45`, i.e. lengths are inches / 0.45.
INCH = 0.0254

# Descriptive joint names: build_species_info embeds them with T5 after splitting CamelCase
# (`LeftUpLeg` -> "Left Up Leg"). No digits — those are stripped, Spine1/Spine2 would collide.
JOINT_NAMES = {
    'root': 'Hips',
    'lhipjoint': 'LeftHipJoint', 'lfemur': 'LeftUpLeg', 'ltibia': 'LeftLeg',
    'lfoot': 'LeftFoot', 'ltoes': 'LeftToeBase',
    'rhipjoint': 'RightHipJoint', 'rfemur': 'RightUpLeg', 'rtibia': 'RightLeg',
    'rfoot': 'RightFoot', 'rtoes': 'RightToeBase',
    'lowerback': 'LowerBack', 'upperback': 'UpperBack', 'thorax': 'Thorax',
    'lowerneck': 'LowerNeck', 'upperneck': 'UpperNeck', 'head': 'Head',
    'lclavicle': 'LeftShoulder', 'lhumerus': 'LeftArm', 'lradius': 'LeftForeArm',
    'lwrist': 'LeftWrist', 'lhand': 'LeftHand', 'lfingers': 'LeftFingers', 'lthumb': 'LeftThumb',
    'rclavicle': 'RightShoulder', 'rhumerus': 'RightArm', 'rradius': 'RightForeArm',
    'rwrist': 'RightWrist', 'rhand': 'RightHand', 'rfingers': 'RightFingers', 'rthumb': 'RightThumb',
}
END_NAMES = {
    'head': 'HeadTop', 'ltoes': 'LeftToeEnd', 'rtoes': 'RightToeEnd',
    'lfingers': 'LeftFingerTip', 'rfingers': 'RightFingerTip',
    'lthumb': 'LeftThumbTip', 'rthumb': 'RightThumbTip',
}


# --------------------------------------------------------------------------- ASF / AMC

def axis_rot(axis, rad):
    """Column-vector rotation matrices about x/y/z, rad: [F] -> [F, 3, 3]."""
    c, s = np.cos(rad), np.sin(rad)
    o, z = np.ones_like(rad), np.zeros_like(rad)
    if axis == 'x':
        m = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == 'y':
        m = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        m = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.stack([np.stack(r, -1) for r in m], -2)


def euler_rot(axes, deg):
    """Acclaim convention: rotations applied in the listed order (`XYZ` = x first) -> Rz Ry Rx.
    axes: e.g. ['x', 'y', 'z'], deg: [F, len(axes)]."""
    deg = np.atleast_2d(np.asarray(deg, dtype=np.float64))
    m = np.broadcast_to(np.eye(3), (deg.shape[0], 3, 3)).copy()
    for i, a in enumerate(axes):
        m = axis_rot(a, np.deg2rad(deg[:, i])) @ m
    return m


def parse_asf(path):
    """-> dict(length_unit, root_order, root_axis, bones{name: dir, length, axis, axis_order, dof},
    children{name: [names]})."""
    lines = [l.split('#')[0].strip() for l in open(path)]
    asf = {'length_unit': 1.0, 'bones': {}, 'children': {}, 'root_order': None, 'root_axis': 'XYZ'}
    section, bone = None, None
    for line in lines:
        if not line:
            continue
        tok = line.split()
        if tok[0].startswith(':'):
            section = tok[0]
            if section == ':units':
                continue
            if len(tok) == 1:
                continue
        if section == ':units' and tok[0] == 'length':
            asf['length_unit'] = float(tok[1])
        elif section == ':root':
            if tok[0] == 'order':
                asf['root_order'] = [t.lower() for t in tok[1:]]
            elif tok[0] == 'axis':
                asf['root_axis'] = tok[1]
        elif section == ':bonedata':
            if tok[0] == 'begin':
                bone = {'dof': [], 'axis': np.zeros(3), 'axis_order': 'XYZ'}
            elif tok[0] == 'end':
                asf['bones'][bone['name']] = bone
                bone = None
            elif bone is not None:
                if tok[0] == 'name':
                    bone['name'] = tok[1]
                elif tok[0] == 'direction':
                    bone['dir'] = np.array([float(v) for v in tok[1:4]])
                elif tok[0] == 'length':
                    bone['length'] = float(tok[1])
                elif tok[0] == 'axis':
                    bone['axis'] = np.array([float(v) for v in tok[1:4]])
                    bone['axis_order'] = tok[4] if len(tok) > 4 else 'XYZ'
                elif tok[0] == 'dof':
                    bone['dof'] = [t.lower() for t in tok[1:]]
        elif section == ':hierarchy':
            if tok[0] in ('begin', 'end'):
                continue
            asf['children'].setdefault(tok[0], []).extend(tok[1:])
    if asf['root_order'] is None:
        raise ValueError(f'{path}: no root order')
    return asf


def parse_amc(path):
    """-> {bone: [F, ndof] float64} (frames in file order)."""
    frames, cur = [], None
    for line in open(path):
        s = line.strip()
        if not s or s[0] in '#:':
            continue
        tok = s.split()
        if len(tok) == 1 and tok[0].isdigit():
            cur = {}
            frames.append(cur)
        elif cur is not None:
            cur[tok[0]] = [float(v) for v in tok[1:]]
    if not frames:
        return {}, 0
    out = {}
    for name in frames[0]:
        n = len(frames[0][name])
        out[name] = np.array([f.get(name, [0.0] * n) for f in frames], dtype=np.float64)
    return out, len(frames)


def build_skeleton(asf):
    """Joints in DFS order. Each: name, asf bone (None for root / end joints), parent, offset
    (meters, rest pose = ASF zero pose), is_end."""
    to_m = INCH / asf['length_unit']
    joints = []

    def bone_vec(b):
        return asf['bones'][b]['dir'] * asf['bones'][b]['length'] * to_m

    def visit(bone, parent_idx, offset):
        idx = len(joints)
        joints.append({'name': JOINT_NAMES.get(bone, bone), 'bone': bone, 'parent': parent_idx,
                       'offset': offset, 'is_end': False})
        kids = asf['children'].get(bone, [])
        tip = np.zeros(3) if bone == 'root' else bone_vec(bone)
        for c in kids:
            visit(c, idx, tip)
        if not kids and bone != 'root':
            joints.append({'name': END_NAMES.get(bone, bone + 'End'), 'bone': None, 'parent': idx,
                           'offset': tip, 'is_end': True})

    visit('root', -1, np.zeros(3))
    return joints


def amc_to_local(asf, joints, amc, n_frames):
    """Per-joint local rotation matrices [F, J, 3, 3] and root translation [F, 3] (meters).
    ASF: global bone matrix = parent global @ C R(dof) C^-1, so the BVH local rotation of the
    joint at the bone start is C R C^-1 (C = bone axis frame)."""
    to_m = INCH / asf['length_unit']
    J = len(joints)
    local = np.broadcast_to(np.eye(3), (n_frames, J, 3, 3)).copy()

    root = amc['root']
    order = asf['root_order']
    t_idx = [order.index(f't{a}') for a in 'xyz']
    r_axes = [o[1] for o in order if o.startswith('r')]
    r_idx = [order.index(f'r{a}') for a in r_axes]
    trans = root[:, t_idx] * to_m
    C = euler_rot(list(asf['root_axis'].lower()), np.zeros((1, 3)))[0]
    local[:, 0] = C @ euler_rot(r_axes, root[:, r_idx]) @ C.T

    for j, jt in enumerate(joints):
        b = jt['bone']
        if b is None or b == 'root':
            continue
        bone = asf['bones'][b]
        if not bone['dof'] or b not in amc:
            continue
        axes = [d[1] for d in bone['dof']]   # rx -> x
        C = euler_rot(list(bone['axis_order'].lower()), bone['axis'][None])[0]
        local[:, j] = C @ euler_rot(axes, amc[b]) @ C.T
    return local, trans


def asf_positions(asf, joints, local, trans):
    """Joint positions straight from the ASF chain (independent of the BVH writer/reader),
    used by --verify."""
    F, J = local.shape[:2]
    glob_r = np.zeros_like(local)
    pos = np.zeros((F, J, 3))
    for j, jt in enumerate(joints):
        p = jt['parent']
        if p < 0:
            glob_r[:, j] = local[:, j]
            pos[:, j] = trans
        else:
            glob_r[:, j] = glob_r[:, p] @ local[:, j]
            pos[:, j] = pos[:, p] + glob_r[:, p] @ jt['offset']
    return pos


# --------------------------------------------------------------------------------- C3D

def c3d_fps(path):
    """3D frame rate from a C3D header (words 11-12), honoring Intel / DEC / MIPS floats."""
    with open(path, 'rb') as f:
        head = f.read(512)
        f.seek((head[0] - 1) * 512)
        param = f.read(4)
    raw = head[20:24]
    proc = param[3] - 83                  # 1 Intel, 2 DEC, 3 MIPS
    if proc == 2:
        return struct.unpack('<f', raw[2:4] + raw[0:2])[0] / 4.0
    if proc == 3:
        return struct.unpack('>f', raw)[0]
    return struct.unpack('<f', raw)[0]


def index_c3d(cmu_root):
    out = {}
    for p in glob.glob(os.path.join(cmu_root, '**', '*.c3d'), recursive=True):
        trial = os.path.splitext(os.path.basename(p))[0].lower()
        try:
            fps = c3d_fps(p)
        except Exception:
            continue
        if 1.0 <= fps <= 1000.0:
            out[trial] = fps
    return out


# ------------------------------------------------------------------------------- convert

def write_bvh(path, joints, local, trans, frametime):
    rot = torch.from_numpy(local.reshape(-1, 3, 3))
    euler = torch.rad2deg(matrix_to_euler_angles(rot, 'ZYX')).reshape(local.shape[0], len(joints), 3)
    offsets = np.stack([jt['offset'] for jt in joints])
    positions = np.broadcast_to(offsets, (local.shape[0],) + offsets.shape).copy()
    positions[:, 0] = trans
    BVH.save_dict(path, {
        'rotations': euler.numpy(),
        'positions': positions,
        'offsets': offsets,
        'parents': np.array([jt['parent'] for jt in joints]),
        'names': [jt['name'] for jt in joints],
        'order': 'zyx',
        'frametime': frametime,
    }, fps=1.0 / frametime)


def chunk_bounds(n, max_frames):
    if max_frames <= 0 or n <= max_frames:
        return [(0, n)]
    k = -(-n // max_frames)
    edges = np.linspace(0, n, k + 1).round().astype(int)
    return list(zip(edges[:-1], edges[1:]))


def find_trials(cmu_root, subjects):
    asfs = sorted(glob.glob(os.path.join(cmu_root, '**', '*.asf'), recursive=True))
    trials = []
    for asf in asfs:
        subj = os.path.splitext(os.path.basename(asf))[0]
        if subjects and subj not in subjects:
            continue
        for amc in sorted(glob.glob(os.path.join(os.path.dirname(asf), '*.amc'))):
            trials.append((subj, asf, amc))
    return trials


def convert(args):
    subjects = set(s.strip() for s in args.subjects.split(',')) if args.subjects else None
    trials = find_trials(args.cmu_root, subjects)
    if not trials:
        raise SystemExit(f'no ASF/AMC found under {args.cmu_root}')
    print(f'[convert] {len(trials)} trials; reading C3D frame rates ...')
    fps_of = index_c3d(args.cmu_root)
    motions = os.path.join(args.out_root, 'motions')
    os.makedirs(motions, exist_ok=True)

    asf_cache, manifest, no_c3d, skipped, verify_left = {}, [], [], [], args.verify
    worst = 0.0
    for subj, asf_path, amc_path in tqdm(trials, desc='ASF/AMC -> BVH', ncols=100):
        trial = os.path.splitext(os.path.basename(amc_path))[0]
        if asf_path not in asf_cache:
            asf = parse_asf(asf_path)
            asf_cache[asf_path] = (asf, build_skeleton(asf))
        asf, joints = asf_cache[asf_path]

        src_fps = fps_of.get(trial.lower())
        if src_fps is None:
            no_c3d.append(trial)
            src_fps = args.default_fps
        try:
            amc, n = parse_amc(amc_path)
            if 'root' not in amc:
                raise ValueError('no root channel')
            stride = src_fps / args.fps
            if abs(stride - round(stride)) < 1e-3:
                keep = np.arange(0, n, int(round(stride)))
                frametime = 1.0 / args.fps
            else:          # non-integer ratio: write at the source rate, save_dict slerps to --fps
                keep = np.arange(n)
                frametime = 1.0 / src_fps
            amc = {k: v[keep] for k, v in amc.items()}
            local, trans = amc_to_local(asf, joints, amc, len(keep))
        except Exception as e:
            skipped.append((trial, str(e)))
            continue

        out_fps = args.fps
        n_out = round(len(keep) * frametime * out_fps)
        if n_out < args.min_frames:
            skipped.append((trial, f'{n_out} frames < {args.min_frames}'))
            continue

        # chunk on the output timeline (frametime may still be the source rate here)
        per_out = frametime * out_fps
        for k, (a, b) in enumerate(chunk_bounds(len(keep), int(round(args.max_frames / per_out)))):
            name = f'{args.species}#{trial}_c{k:02d}'
            path = os.path.join(motions, name + '.bvh')
            write_bvh(path, joints, local[a:b], trans[a:b], frametime)
            manifest.append({'seq': name, 'subject': subj, 'trial': trial, 'src_fps': src_fps,
                             'frames': int(round((b - a) * per_out))})
            if verify_left > 0 and frametime == 1.0 / args.fps:
                verify_left -= 1
                anim, _, _ = BVH.load(path)
                got = animation.positions_global(anim)
                ref = asf_positions(asf, joints, local[a:b], trans[a:b])
                worst = max(worst, float(np.abs(got - ref).max()))

    with open(os.path.join(args.out_root, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=0)
    n_frames = sum(m['frames'] for m in manifest)
    print(f'[convert] wrote {len(manifest)} clips ({n_frames} frames at {args.fps:g} fps, '
          f'{len(joints)} joints) -> {motions}')
    if args.verify:
        print(f'[verify] BVH round trip vs ASF chain: max joint error {worst * 1000:.4f} mm '
              f'over {args.verify - verify_left} clips')
    if no_c3d:
        print(f'[convert] {len(no_c3d)} trials have no C3D; assumed {args.default_fps:g} fps '
              f'(subjects {sorted(set(t.split("_")[0] for t in no_c3d))})')
    if skipped:
        print(f'[convert] skipped {len(skipped)} trials:')
        for t, why in skipped[:20]:
            print(f'   {t}: {why}')
    write_split(args, manifest)


def write_split(args, manifest):
    """Hold out whole subjects (same person never in train and test). Test uses the y0 view."""
    subjects = sorted({m['subject'] for m in manifest})
    if args.test_subjects:
        test = set(s.strip() for s in args.test_subjects.split(','))
    else:
        n = max(1, round(len(subjects) * args.test_fraction)) if len(subjects) > 1 else 0
        test = set(random.Random(args.seed).sample(subjects, n))
    split = {'cmu_test': {m['seq']: [0] for m in manifest if m['subject'] in test}}
    path = os.path.join(args.out_root, 'split.json')
    with open(path, 'w') as f:
        json.dump(split, f, indent=1)
    print(f'[split] test subjects {sorted(test)}: {len(split["cmu_test"])} clips -> {path}')


# ---------------------------------------------------------------------- stages 5-8 (reuse)

def run(cmd, env=None):
    print('[run]', ' '.join(cmd), flush=True)
    # the stage scripts print emoji, which a cp1252 Windows console cannot encode
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', **(env or {})}
    subprocess.run(cmd, check=True, cwd=REPO_ROOT, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cmu_root', default='datasets/cmu', help='folder holding the CMU ASF/AMC (and C3D) downloads')
    ap.add_argument('--out_root', default='datasets/cmu_pose2rot')
    ap.add_argument('--species', default='CMU', help='species name (prefix before # in clip names)')
    ap.add_argument('--subjects', default='', help='comma list of subject ids to convert (default: all)')
    ap.add_argument('--stages', default=','.join(STAGES), help=f'comma list out of {STAGES}')
    ap.add_argument('--fps', type=float, default=30.0, help='output frame rate')
    ap.add_argument('--default_fps', type=float, default=120.0, help='source fps for trials without a C3D file')
    ap.add_argument('--max_frames', type=int, default=300, help='split clips longer than this (output frames); 0 = never')
    ap.add_argument('--min_frames', type=int, default=48, help='drop clips shorter than this (= train seq_len)')
    ap.add_argument('--angles', default='0,90,180,270', help='yaw views per clip (stage 7 needs 0,90,180,270 or just 0)')
    ap.add_argument('--workers', type=int, default=8, help='processes for the yaw rotation stage')
    ap.add_argument('--test_subjects', default='', help='comma list of held-out subjects (default: random --test_fraction)')
    ap.add_argument('--test_fraction', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--verify', type=int, default=3, help='check the BVH round trip on the first N clips')
    args = ap.parse_args()

    stages = [s.strip() for s in args.stages.split(',') if s.strip()]
    unknown = set(stages) - set(STAGES)
    if unknown:
        ap.error(f'unknown stages {sorted(unknown)}; choose from {STAGES}')
    args.cmu_root = os.path.abspath(args.cmu_root)
    args.out_root = os.path.abspath(args.out_root)
    py = sys.executable

    if 'convert' in stages:
        convert(args)
    if 'rotate_bvh' in stages:
        run([py, 'preprocess/rotate_bvh_parallel.py'],
            env={'ZOO_ROOT': args.out_root, 'BVH_SRC': os.path.join(args.out_root, 'motions'),
                 'BVH_ANGLES': args.angles, 'BVH_WORKERS': str(args.workers)})
    if 'extract_pose' in stages:
        # scale 1: `position` stays in the BVH's units. The loader divides positions and the BVH rest
        # offsets by the same global_scale, so only then do bone lengths in both agree (and fk_l1 is
        # meaningful). The zoo pipeline's mesh scale leaves them differing by a per-species factor.
        run([py, 'preprocess/extract_bvh_pose.py', '--dataset_root', args.out_root, '--auto_scale', 'none'])
    if 'species_info' in stages:
        run([py, 'preprocess/build_species_info.py', '--dataset_root', args.out_root])
    if 'scale_cache' in stages:
        run([py, 'preprocess/build_scale_cache.py', '--bvh_pose_root', os.path.join(args.out_root, 'bvh_pose'),
             '--output', os.path.join(args.out_root, 'cache', '__mesh2pose1002_species_scale_cache.pkl')])
    print('[prepare_cmu] done:', ', '.join(stages))


if __name__ == '__main__':
    main()
