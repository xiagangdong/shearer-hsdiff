import argparse
import sys
from pathlib import Path

import numpy as np
# Requires PyYAML; install project dependencies with `pip install -e diffusion_consistency_radar`.
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
CM_ROOT = REPO_ROOT / "diffusion_consistency_radar"
if str(CM_ROOT) not in sys.path:
    sys.path.insert(0, str(CM_ROOT))

from cm.radar_point_utils import (  # noqa: E402
    inherit_doppler_rcs_from_raw,
    merge_raw_and_generated,
    save_enhanced_point_cloud,
)
from cm.vod_radar_lidar_dataset import VoDRadarLidarDataset  # noqa: E402


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_points(name, points, cols):
    if points.ndim != 2 or points.shape[1] != cols:
        raise AssertionError(f"{name} must have shape Nx{cols}, got {points.shape}")
    if points.size and not np.isfinite(points).all():
        raise AssertionError(f"{name} contains NaN or Inf")


def sample_generated_xyz(lidar_ref, max_generated_points, rng):
    if max_generated_points is None or max_generated_points <= 0:
        return lidar_ref
    if lidar_ref.shape[0] <= max_generated_points:
        return lidar_ref
    indices = rng.choice(lidar_ref.shape[0], size=max_generated_points, replace=False)
    return lidar_ref[np.sort(indices)]


def main():
    parser = argparse.ArgumentParser(
        description="Export pseudo-enhanced VoD radar point clouds using LiDAR reference geometry."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_samples", type=int, default=3)
    parser.add_argument("--max_generated_points", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--knn_k", type=int, default=None)
    parser.add_argument("--knn_sigma", type=float, default=None)
    parser.add_argument("--knn_max_radius", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    knn_k = int(args.knn_k if args.knn_k is not None else cfg.get("knn_k", 5))
    knn_sigma = float(args.knn_sigma if args.knn_sigma is not None else cfg.get("knn_sigma", 0.5))
    knn_max_radius = float(
        args.knn_max_radius if args.knn_max_radius is not None else cfg.get("knn_max_radius", 1.0)
    )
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

    output_dir = Path(args.output_dir)
    npy_dir = output_dir / "npy"
    txt_dir = output_dir / "txt"
    rng = np.random.default_rng(args.seed)
    max_samples = len(dataset) if args.max_samples <= 0 else min(args.max_samples, len(dataset))

    print(
        "inheritance_params knn_k={knn_k} knn_sigma={knn_sigma} "
        "knn_max_radius={knn_max_radius}".format(
            knn_k=knn_k,
            knn_sigma=knn_sigma,
            knn_max_radius=knn_max_radius,
        )
    )

    for index in range(max_samples):
        sample = dataset[index]
        frame_id = sample["frame_id"]
        raw_radar = sample["radar"]
        lidar_ref = sample["lidar_ref"]
        check_points("raw_radar", raw_radar, 5)
        check_points("lidar_ref", lidar_ref, 3)

        generated_xyz = sample_generated_xyz(lidar_ref, args.max_generated_points, rng)
        generated_points, valid_mask = inherit_doppler_rcs_from_raw(
            generated_xyz,
            raw_radar,
            k=knn_k,
            sigma=knn_sigma,
            max_radius=knn_max_radius,
        )
        enhanced = merge_raw_and_generated(raw_radar, generated_points)
        check_points("generated_points", generated_points, 5)
        check_points("enhanced", enhanced, 5)
        if generated_points.shape[0] != int(valid_mask.sum()):
            raise AssertionError("valid_mask count does not match generated point count")

        npy_path = npy_dir / f"{frame_id}.npy"
        txt_path = txt_dir / f"{frame_id}.txt"
        save_enhanced_point_cloud(enhanced, npy_path)
        save_enhanced_point_cloud(enhanced, txt_path)

        loaded = np.load(npy_path)
        check_points("loaded_enhanced", loaded, 5)

        print(
            "frame_id={frame_id} raw_count={raw_count} lidar_ref_count={lidar_count} "
            "valid_generated_count={valid_generated} enhanced_count={enhanced_count} "
            "npy={npy_path} txt={txt_path}".format(
                frame_id=frame_id,
                raw_count=raw_radar.shape[0],
                lidar_count=lidar_ref.shape[0],
                valid_generated=generated_points.shape[0],
                enhanced_count=enhanced.shape[0],
                npy_path=npy_path,
                txt_path=txt_path,
            )
        )

    print("Pseudo-enhanced VoD export complete.")


if __name__ == "__main__":
    main()
