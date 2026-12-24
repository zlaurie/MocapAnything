# Fits the training targets of data.spine_target = "ik_fit" once (data/ik_fit.py), before training:
# for every track of data.positions_glob and both splits, the clips as the dataset builds them
# (positions_dataset.split_frames, positions_json.track_clips), fitted, written to the track's cache
# (ik_fit.cache_file: <track folder>/ik_fit/<track>_<split>_<settings hash>.npz). Caches that exist
# are skipped (an interrupted run can be restarted). Long on the full data: run it on the training
# machine (e.g. overnight).
#   python -m train.fit_targets --config configs/train/<the run's config>.yaml
# Checks: --max-seconds N fits only each track's first N seconds per split, into ik_fit_check/
# (never read by training).
import argparse
import glob
import os
import time

import numpy as np
import torch

from data.ik_fit import cache_file, fit_clips
from data.positions_dataset import split_frames
from data.positions_json import get_layout, load_rig, track_clips
from utils.config_utils import load_yaml_config
from utils.logger import logger


def main():
    parser = argparse.ArgumentParser(description="Fit the ik_fit training targets (data/ik_fit.py)")
    parser.add_argument("--config", required=True, help="the training YAML (its data section)")
    parser.add_argument("--max-seconds", type=float, default=None, help="checks: only each track's first seconds, into ik_fit_check/")
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)["data"]
    if cfg.get("spine_target") != "ik_fit":
        raise RuntimeError(f"{args.config}: data.spine_target is {cfg.get('spine_target')!r}, not 'ik_fit'")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    patterns = cfg["positions_glob"]
    patterns = [patterns] if isinstance(patterns, str) else patterns
    files = sorted({f for p in patterns for f in glob.glob(p)})
    if not files:
        raise RuntimeError(f"no npz matches data.positions_glob={patterns}")
    layout = get_layout(cfg, load_rig(cfg))

    for path in files:
        data = np.load(path)
        ts, ids, P = data["ts"], [str(i) for i in data["joint_ids"]], data["positions"]
        for split in ("train", "test"):
            out = cache_file(path, split, cfg)
            if args.max_seconds is not None:
                out = out.replace(os.sep + "ik_fit" + os.sep, os.sep + "ik_fit_check" + os.sep)
            if os.path.exists(out):
                logger.info(f"[fit_targets] {out} exists, skipped")
                continue

            # step 1: the split's clips, as the dataset builds them
            sel = split_frames(ts, split, cfg.get("test_fraction", 0.1))
            if args.max_seconds is not None and sel.any():
                sel &= ts < ts[sel][0] + 1000 * args.max_seconds
            if sel.sum() < 2:
                continue
            tag = os.path.splitext(os.path.basename(path))[0] + "_"
            racket = data["racket"][sel] if "racket" in data else None   # data.hand_on_racket
            clips = track_clips(ts[sel], ids, P[sel], cfg, layout, tag=tag, racket=racket)

            # step 2: the fit, then the cache (one array per clip, its name the key)
            start = time.time()
            fitted = fit_clips(clips, cfg, device)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            np.savez(out, **{rel: positions.astype(np.float32) for rel, positions in fitted.items()})
            frames = sum(len(c["positions"]) for c in clips)
            logger.info(f"[fit_targets] {path} {split}: {len(clips)} clips, {frames} frames fitted on {device} "
                        f"in {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
