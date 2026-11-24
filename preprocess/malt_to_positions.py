# Tracking stream (.malt manifest) -> one positions npz per track, for position-only pose2rot
# fine-tuning (data/positions_dataset.py, configs/train/train_pose2rot_positions.yaml).
#
#   python -m preprocess.malt_to_positions --url https://.../raw-position/stream.malt --out_dir datasets/tennis_positions
#
# The manifest (YAML, served gzip) lists segments; each segment is a sequence of frames, every
# frame a 4-byte little-endian length followed by a TrackingFrame protobuf (same reading as
# datalab-skeleton src/proto/extract_data.py). Joints with type >= 100 (racket / equipment) and
# items without a skeleton (ball) are dropped, and so are incomplete frames (complete_frames: the
# stream sends some frames with the centroid only).
#
# Output <out_dir>/<name>__<track>.npz:
#   ts         [N] int64      frame timestamps (ms), sorted, unique; dropped frames leave gaps
#   joint_ids  [K] str        json joint ids (OpenPose BODY_25 + tennis hand points, see data/positions_json.py)
#   positions  [N,K,3] f32    positions as streamed (meters, z-up), NaN where a rare joint is missing
# plus <out_dir>/<name>__meta.json (manifest metadata, url, per-track frame counts).
import argparse
import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import yaml
from tqdm import tqdm

from preprocess.arisetracking_v3_generic_pb2 import TrackingFrame

MAX_JOINT_TYPE = 100   # body joints; >= 100 is equipment


def complete_frames(P):
    """Mask [N] of the frames that have every joint most frames have (>= 50%). The others (centroid
    only) are useless to pose2rot; dropping them leaves gaps, which split clips."""
    common = np.isfinite(P).all(-1).mean(0) >= 0.5
    return np.isfinite(P[:, common]).all(axis=(1, 2))


def segment_url(seg, manifest_url):
    url = seg.get("url")
    if url and "http" not in url:   # relative to the manifest
        url = "/".join(manifest_url.split("/")[:-1]) + "/" + url
    return url


def parse_segment(buf):
    """bytes of one segment -> {track: (ts [n], joint ids [K], positions [n,K,3] NaN = missing)},
    frames with a skeleton only."""
    tracks = {}
    i, frame = 0, TrackingFrame()
    while i + 4 <= len(buf):
        n = struct.unpack("<i", buf[i:i + 4])[0]
        i += 4
        if n <= 0 or i + n > len(buf):
            break
        frame.ParseFromString(buf[i:i + n])
        i += n
        for item in frame.items:
            if not item.HasField("skeleton"):
                continue
            joints = {str(j.type): (j.position.x, j.position.y, j.position.z)
                      for j in item.skeleton.joints if j.type < MAX_JOINT_TYPE}
            if joints:
                tracks.setdefault(item.id, []).append((frame.time, joints))
    return {track: to_arrays(frames) for track, frames in tracks.items()}


def to_arrays(frames):
    ids = sorted({k for _, j in frames for k in j}, key=int)
    col = {jid: k for k, jid in enumerate(ids)}
    P = np.full((len(frames), len(ids), 3), np.nan, dtype=np.float32)
    for i, (_, j) in enumerate(frames):
        for jid, p in j.items():
            P[i, col[jid]] = p
    return np.array([t for t, _ in frames], dtype=np.int64), ids, P


def fetch(url, retries=3):
    for k in range(retries):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            if k == retries - 1:
                print(f"[skip] {url}: {e}")
    return None


def fetch_and_parse(url):   # in the worker threads: only the parsed arrays are kept, not the raw bytes
    buf = fetch(url)
    return {} if buf is None else parse_segment(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="stream.malt manifest URL")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", default=None, help="file prefix; default: the replay id in the URL")
    ap.add_argument("--workers", type=int, default=8, help="parallel segment downloads")
    ap.add_argument("--first_segment", type=int, default=0)
    ap.add_argument("--max_segments", type=int, default=None, help="only this many segments (quick test)")
    args = ap.parse_args()

    r = requests.get(args.url, timeout=60)
    r.raise_for_status()
    manifest = yaml.safe_load(r.text)
    segs = [s for s in manifest.get("segments", []) if s.get("available", True) and s.get("url")]
    segs = segs[args.first_segment:]
    if args.max_segments:
        segs = segs[:args.max_segments]
    name = args.name or args.url.rstrip("/").split("/")[-3]   # .../Replay/<id>/raw-position/stream.malt
    print(f"{name}: {len(segs)} segments, metadata {manifest.get('metadata')}")

    per_track = {}   # track -> list of per-segment (ts, ids, positions)
    urls = [segment_url(s, args.url) for s in segs]
    with ThreadPoolExecutor(args.workers) as pool:
        for tracks in tqdm(pool.map(fetch_and_parse, urls), total=len(urls), desc="segments"):
            for track, piece in tracks.items():
                per_track.setdefault(track, []).append(piece)

    os.makedirs(args.out_dir, exist_ok=True)
    counts = {}
    for track, pieces in per_track.items():
        ids = sorted({k for _, piece_ids, _ in pieces for k in piece_ids}, key=int)
        col = {jid: k for k, jid in enumerate(ids)}
        ts = np.concatenate([t for t, _, _ in pieces])
        P = np.full((len(ts), len(ids), 3), np.nan, dtype=np.float32)
        i = 0
        for t, piece_ids, piece_P in pieces:
            P[i:i + len(t), [col[k] for k in piece_ids]] = piece_P
            i += len(t)
        order = np.argsort(ts, kind="stable")
        ts, P = ts[order], P[order]
        keep = np.concatenate([[True], np.diff(ts) > 0])   # duplicate timestamps: keep the first
        n_dup = int((~keep).sum())
        keep &= complete_frames(P)
        n_incomplete = len(ts) - n_dup - int(keep.sum())
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in track)
        path = os.path.join(args.out_dir, f"{name}__{safe}.npz")
        np.savez_compressed(path, ts=ts[keep], joint_ids=np.array(ids), positions=P[keep])
        counts[track] = int(keep.sum())
        print(f"  {track}: {keep.sum()} frames, {len(ids)} joints ({n_incomplete} incomplete frames dropped) -> {path}")

    with open(os.path.join(args.out_dir, f"{name}__meta.json"), "w") as f:
        json.dump({"url": args.url, "metadata": manifest.get("metadata"), "segments": len(segs),
                   "frames_per_track": counts}, f, indent=2)


if __name__ == "__main__":
    main()
