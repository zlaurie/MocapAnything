### sample_positions_json.py ###
# Cut a short test clip out of a large positions-only tracking export
# ({timestamp_ms: {track_id: {joint_id: [x, y, z]}}}), keeping the same format, so it can be
# fed to `inference.pose2rot` with data.source: json.
#
# The clip is a run of consecutive frames without gaps for one track: either a random one
# (reproducible with --seed) or the one starting at --start_ms.
#
#   python preprocess/sample_positions_json.py --input skeletons_soccer.json --output examples/positions_json/soccer_clip.json
import argparse
import json
import os
import random

import numpy as np


def continuous_runs(ts, max_gap):
    """separate the run into separate runs if timestamp gap is too big"""
    runs, cur = [], [ts[0]]
    for a, b in zip(ts, ts[1:]):
        if b - a <= max_gap:
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    return runs


def main():
    ap = argparse.ArgumentParser(description="Cut a gap-free clip out of a positions json")
    ap.add_argument("--input", required=True, help="large json {timestamp_ms: {track_id: {joint_id: [x,y,z]}}}")
    ap.add_argument("--output", required=True, help="where to write the clip (same format)")
    ap.add_argument("--frames", type=int, default=300, help="clip length in frames (300 = 12 s at 25 fps)")
    ap.add_argument("--seed", type=int, default=42, help="random seed for picking the clip")
    ap.add_argument("--track", default=None, help="track id; default: the track with the most frames")
    ap.add_argument("--start_ms", type=int, default=None, help="take the clip starting at this timestamp instead of a random one")
    ap.add_argument("--max_gap_ms", type=float, default=None, help="larger steps split runs; default: median step + 1 ms")
    args = ap.parse_args()

    args.output = f"{args.output[:-5]}_{args.seed}.json"

    # load json
    print(f"loading {args.input} ...")
    data = json.load(open(args.input))

    # get number of skeletons
    counts = {}
    for frame in data.values():
        for tid in frame:
            counts[tid] = counts.get(tid, 0) + 1
    if not counts:
        raise SystemExit("no skeletons in the file")

    # get skeleton to track
    track = args.track or max(counts, key=counts.get)

    ts = sorted(int(t) for t, frame in data.items() if track in frame)      # sorts timestamps
    step = float(np.median(np.diff(ts)))                                    # median step
    max_gap = args.max_gap_ms if args.max_gap_ms is not None else step + 1  # max gap btwn timestamps
    print(f"track {track}: {len(ts)} frames ({len(counts)} track(s)), step {step:.0f} ms")

    runs = continuous_runs(ts, max_gap)
    if args.start_ms is not None:
        run = next((r for r in runs if args.start_ms in r), None)
        if run is None:
            raise SystemExit(f"no frame at {args.start_ms} ms for this track")
        s = run.index(args.start_ms)
        if len(run) - s < args.frames:
            raise SystemExit(f"only {len(run) - s} gap-free frames from {args.start_ms} ms (need {args.frames})")
    else:
        long_runs = [r for r in runs if len(r) >= args.frames]
        if not long_runs:
            raise SystemExit(f"no gap-free run of {args.frames} frames (longest: {max(len(r) for r in runs)})")
        rng = random.Random(args.seed)
        run = rng.choice(long_runs)
        s = rng.randrange(0, len(run) - args.frames + 1)
        print(f"{len(long_runs)} gap-free run(s) of >= {args.frames} frames; picked one of {len(run)} frames, offset {s}")
    sel = run[s:s + args.frames]

    clip = {str(t): {track: data[str(t)][track]} for t in sel}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(clip, f)
    print(f"wrote {args.output}: {len(sel)} frames, {sel[0]} .. {sel[-1]} ms "
          f"({(sel[-1] - sel[0]) / 1000:.1f} s), {os.path.getsize(args.output) // 1024} KB")


if __name__ == "__main__":
    main()
