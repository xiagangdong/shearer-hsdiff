import argparse
import sys
from pathlib import Path

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
CM_ROOT = REPO_ROOT / "diffusion_consistency_radar"
if str(CM_ROOT) not in sys.path:
    sys.path.insert(0, str(CM_ROOT))

from cm.vod_radar_lidar_dataset import VoDRadarLidarDataset  # noqa: E402


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def assert_shape_and_finite(name, arr, cols):
    if arr.ndim != 2 or arr.shape[1] != cols:
        raise AssertionError(f"{name} must have shape Nx{cols}, got {arr.shape}")
    if arr.size and not np.isfinite(arr).all():
        raise AssertionError(f"{name} contains NaN or Inf")


def main():
    parser = argparse.ArgumentParser(description="Check View-of-Delft radar-LiDAR dataset loading.")
    parser.add_argument("--config", required=True, help="Path to configs/vod_densification.yaml")
    parser.add_argument("--num-samples", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset = VoDRadarLidarDataset(
        dataset_root=cfg["dataset_root"],
        radar_dir=cfg["radar_dir"],
        lidar_dir=cfg["lidar_dir"],
        calib_path=cfg.get("calib_path"),
        split_file=cfg.get("split_file"),
        frame_ids=cfg.get("sequence_list"),
        output_frame=cfg.get("output_frame", "radar"),
        radar_fov=cfg.get("radar_fov", {}),
        lidar_ref_voxel_size=cfg.get("lidar_ref_voxel_size", 0.0),
        return_torch=False,
    )

    print(f"dataset_size={len(dataset)}")
    empty_lidar_ref = 0
    for i in range(min(args.num_samples, len(dataset))):
        sample = dataset[i]
        radar = sample["radar"]
        lidar_ref = sample["lidar_ref"]
        assert_shape_and_finite("radar", radar, 5)
        assert_shape_and_finite("lidar_ref", lidar_ref, 3)
        if (
            sample["metadata"]["lidar_ref_voxel_size"] > 0
            and sample["metadata"]["num_lidar_after_downsample"] > sample["metadata"]["num_lidar_after_fov"]
        ):
            raise AssertionError("LiDAR downsampling increased point count unexpectedly")
        if lidar_ref.shape[0] == 0:
            empty_lidar_ref += 1
        print(
            "frame_id={frame_id} radar_shape={radar_shape} "
            "lidar_ref_shape={lidar_shape} lidar_before_fov={before} "
            "lidar_after_fov={after_fov} lidar_after_downsample={after_downsample}".format(
                frame_id=sample["frame_id"],
                radar_shape=tuple(radar.shape),
                lidar_shape=tuple(lidar_ref.shape),
                before=sample["metadata"]["num_lidar_before_fov"],
                after_fov=sample["metadata"]["num_lidar_after_fov"],
                after_downsample=sample["metadata"]["num_lidar_after_downsample"],
            )
        )

    if empty_lidar_ref:
        print(f"warning: {empty_lidar_ref} checked sample(s) have empty LiDAR reference after FOV crop")

    print("VoD dataset interface check passed.")


if __name__ == "__main__":
    main()
