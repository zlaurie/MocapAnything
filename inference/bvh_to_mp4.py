
import os
import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.logger import logger
from utils.config_utils import load_yaml_config
from utils.npy2bvh import convert_npy_to_bvh
from utils.visualization import plot_bvh_compare
from data.loader_v2 import AnySpeciesPoseDataset, collate_anyspecies_padded

TIME_KEYS = ("position", "rot6d_a", "image_embed")   # batch fields with a time axis (dim 1)


def main(cfg, save_dir, bvh_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    out_cfg = cfg["output"]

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

    with torch.no_grad():
        for it, batch in zip(dataset.items, loader):
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            plot_bvh_compare(
                pred_bvh_path=bvh_path,
                gt_bvh_path=bvh_path,
                species_name=batch["species"][0],
                species_actual=it["rel"].replace("/", "_").split("#", 1)[-1],
                save_dir=save_dir,
                fps=out_cfg.get("fps", 30),
            )

    logger.info(f"Outputs written to {save_dir}")


if __name__ == "__main__":
    save_dir = "./outputs/videos"
    bvh_path = "datasets/cmu_soccer/bvh/CMU#01_01_c01/y0.bvh"
    main(load_yaml_config("configs/inference/inference_pose2rot_from_rot.yaml"), save_dir, bvh_path)
