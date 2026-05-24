from pathlib import Path
from typing import Tuple, Union

import numpy as np


def _check_array(name: str, arr: np.ndarray, cols: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != cols:
        raise ValueError(f"{name} must have shape Nx{cols}, got {arr.shape}")
    if arr.size and not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return arr


def inherit_doppler_rcs_from_raw(
    generated_xyz: np.ndarray,
    raw_radar_points: np.ndarray,
    k: int = 5,
    sigma: float = 0.5,
    max_radius: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assign Doppler/RCS to generated xyz points from nearby raw radar points.

    Args:
        generated_xyz: Gx3 generated geometry.
        raw_radar_points: Nx5 raw radar points `[x, y, z, doppler, rcs]`.
        k: Number of nearest raw radar neighbors to use.
        sigma: Gaussian distance bandwidth in meters.
        max_radius: Generated points with no raw neighbor within this radius are discarded.

    Returns:
        generated_points: G'x5 generated radar-compatible points.
        valid_mask: G boolean mask indicating retained generated points.
    """

    generated_xyz = _check_array("generated_xyz", generated_xyz, 3)
    raw_radar_points = _check_array("raw_radar_points", raw_radar_points, 5)
    if k <= 0:
        raise ValueError("k must be positive")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if max_radius <= 0:
        raise ValueError("max_radius must be positive")

    valid_mask = np.zeros((generated_xyz.shape[0],), dtype=bool)
    if generated_xyz.shape[0] == 0:
        return np.empty((0, 5), dtype=np.float32), valid_mask
    if raw_radar_points.shape[0] == 0:
        return np.empty((0, 5), dtype=np.float32), valid_mask

    raw_xyz = raw_radar_points[:, :3]
    raw_attr = raw_radar_points[:, 3:5]
    neighbor_count = min(int(k), raw_radar_points.shape[0])
    sigma2 = float(sigma) * float(sigma)
    max_radius2 = float(max_radius) * float(max_radius)

    inherited = []
    for idx, point in enumerate(generated_xyz):
        dist2 = np.sum((raw_xyz - point) ** 2, axis=1)
        nearest = np.argpartition(dist2, neighbor_count - 1)[:neighbor_count]
        nearest = nearest[np.argsort(dist2[nearest])]
        within = nearest[dist2[nearest] <= max_radius2]
        if within.size == 0:
            continue

        weights = np.exp(-dist2[within] / (2.0 * sigma2)).astype(np.float64)
        weight_sum = float(np.sum(weights))
        if weight_sum <= 0 or not np.isfinite(weight_sum):
            continue

        attrs = np.sum(raw_attr[within].astype(np.float64) * weights[:, None], axis=0) / weight_sum
        if not np.isfinite(attrs).all():
            continue

        inherited.append([point[0], point[1], point[2], attrs[0], attrs[1]])
        valid_mask[idx] = True

    if not inherited:
        return np.empty((0, 5), dtype=np.float32), valid_mask
    return np.asarray(inherited, dtype=np.float32), valid_mask


def merge_raw_and_generated(raw_radar_points: np.ndarray, generated_points: np.ndarray) -> np.ndarray:
    raw_radar_points = _check_array("raw_radar_points", raw_radar_points, 5)
    generated_points = _check_array("generated_points", generated_points, 5)
    if raw_radar_points.shape[0] == 0:
        return generated_points.copy()
    if generated_points.shape[0] == 0:
        return raw_radar_points.copy()
    return np.concatenate([raw_radar_points, generated_points], axis=0).astype(np.float32)


def save_enhanced_point_cloud(points: np.ndarray, output_path: Union[str, Path]) -> None:
    points = _check_array("points", points, 5)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    suffix = output_path.suffix.lower()
    if suffix == ".npy":
        np.save(output_path, points)
    elif suffix == ".txt":
        np.savetxt(output_path, points, fmt="%.8f")
    else:
        raise ValueError(f"Unsupported enhanced point cloud format: {output_path.suffix}")
