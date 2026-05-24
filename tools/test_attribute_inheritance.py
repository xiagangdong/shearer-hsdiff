import argparse
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
CM_ROOT = REPO_ROOT / "diffusion_consistency_radar"
if str(CM_ROOT) not in sys.path:
    sys.path.insert(0, str(CM_ROOT))

from cm.radar_point_utils import (  # noqa: E402
    inherit_doppler_rcs_from_raw,
    merge_raw_and_generated,
    save_enhanced_point_cloud,
)


def check_points(name, points, cols):
    if points.ndim != 2 or points.shape[1] != cols:
        raise AssertionError(f"{name} must have shape Nx{cols}, got {points.shape}")
    if points.size and not np.isfinite(points).all():
        raise AssertionError(f"{name} contains NaN or Inf")


def main():
    parser = argparse.ArgumentParser(description="Test Doppler/RCS inheritance with synthetic point clouds.")
    parser.add_argument("--output-dir", default="tmp/attribute_inheritance")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--max-radius", type=float, default=1.0)
    args = parser.parse_args()

    rng = np.random.default_rng(7)
    raw_xyz = rng.normal(loc=0.0, scale=1.0, size=(32, 3)).astype(np.float32)
    doppler = (0.3 * raw_xyz[:, 0] - 0.1 * raw_xyz[:, 1]).astype(np.float32)
    rcs = (10.0 + 2.0 * raw_xyz[:, 2]).astype(np.float32)
    raw_radar = np.column_stack([raw_xyz, doppler, rcs]).astype(np.float32)

    generated_near = raw_xyz[:12] + rng.normal(loc=0.0, scale=0.15, size=(12, 3)).astype(np.float32)
    generated_far = np.asarray([[20.0, 20.0, 20.0], [-20.0, -20.0, 0.0]], dtype=np.float32)
    generated_xyz = np.concatenate([generated_near, generated_far], axis=0)

    generated_points, valid_mask = inherit_doppler_rcs_from_raw(
        generated_xyz,
        raw_radar,
        k=args.k,
        sigma=args.sigma,
        max_radius=args.max_radius,
    )
    enhanced = merge_raw_and_generated(raw_radar, generated_points)

    check_points("raw_radar", raw_radar, 5)
    check_points("generated_xyz", generated_xyz, 3)
    check_points("generated_points", generated_points, 5)
    check_points("enhanced", enhanced, 5)
    if valid_mask.shape != (generated_xyz.shape[0],):
        raise AssertionError(f"valid_mask has wrong shape: {valid_mask.shape}")
    if generated_points.shape[0] != int(valid_mask.sum()):
        raise AssertionError("valid_mask count does not match generated point count")
    if generated_points.shape[0] >= generated_xyz.shape[0]:
        raise AssertionError("Expected far generated points to be discarded")

    output_dir = Path(args.output_dir)
    npy_path = output_dir / "enhanced.npy"
    txt_path = output_dir / "enhanced.txt"
    save_enhanced_point_cloud(enhanced, npy_path)
    save_enhanced_point_cloud(enhanced, txt_path)

    loaded_npy = np.load(npy_path)
    loaded_txt = np.loadtxt(txt_path, dtype=np.float32)
    if loaded_txt.ndim == 1:
        loaded_txt = loaded_txt.reshape(1, -1)
    check_points("loaded_npy", loaded_npy, 5)
    check_points("loaded_txt", loaded_txt, 5)
    if loaded_npy.shape != enhanced.shape or loaded_txt.shape != enhanced.shape:
        raise AssertionError("Saved and reloaded point clouds have inconsistent shapes")

    print(f"raw_shape={raw_radar.shape}")
    print(f"generated_xyz_shape={generated_xyz.shape}")
    print(f"generated_valid_shape={generated_points.shape}")
    print(f"enhanced_shape={enhanced.shape}")
    print(f"valid_generated={int(valid_mask.sum())}/{valid_mask.shape[0]}")
    print(f"saved_npy={npy_path}")
    print(f"saved_txt={txt_path}")
    print("Doppler/RCS inheritance check passed.")


if __name__ == "__main__":
    main()
