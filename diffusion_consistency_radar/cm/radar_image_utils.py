import math
from typing import Tuple

import numpy as np


def radar_points_to_polar_image(
    raw_radar_points: np.ndarray,
    image_size: int = 128,
    max_range: float = 16.0,
    azimuth_min_deg: float = -90.0,
    azimuth_max_deg: float = 90.0,
) -> np.ndarray:
    """Rasterize radar points into a 1xHxW polar occupancy image.

    The current Radar-Diffusion checkpoint expects a 2D range-azimuth condition
    image. This first VoD bridge uses occupancy only and ignores z, Doppler,
    and RCS so the model interface stays unchanged.
    """

    points = np.asarray(raw_radar_points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 5:
        raise ValueError(f"raw_radar_points must have shape Nx5, got {points.shape}")
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    if max_range <= 0:
        raise ValueError("max_range must be positive")
    if azimuth_max_deg <= azimuth_min_deg:
        raise ValueError("azimuth_max_deg must be greater than azimuth_min_deg")
    if points.size and not np.isfinite(points).all():
        raise ValueError("raw_radar_points contains NaN or Inf")

    image = np.zeros((1, image_size, image_size), dtype=np.float32)
    if points.shape[0] == 0:
        return image

    x = points[:, 0]
    y = points[:, 1]
    ranges = np.sqrt(x * x + y * y)
    azimuth = np.rad2deg(np.arctan2(y, x))
    valid = (
        (ranges >= 0.0)
        & (ranges <= float(max_range))
        & (azimuth >= float(azimuth_min_deg))
        & (azimuth <= float(azimuth_max_deg))
    )
    if not np.any(valid):
        return image

    ranges = ranges[valid]
    azimuth = azimuth[valid]

    # Match the original polar_image_to_pcl convention: top rows are far range,
    # left columns are larger azimuth angles.
    row = np.floor(image_size - (ranges / float(max_range)) * image_size).astype(np.int64)
    col = np.floor(
        (float(azimuth_max_deg) - azimuth)
        / (float(azimuth_max_deg) - float(azimuth_min_deg))
        * image_size
    ).astype(np.int64)
    row = np.clip(row, 0, image_size - 1)
    col = np.clip(col, 0, image_size - 1)
    image[0, row, col] = 1.0
    return image


def polar_image_to_xyz(
    polar_image: np.ndarray,
    generated_threshold: float = 64.0,
    max_range: float = 16.0,
    azimuth_min_deg: float = -90.0,
    azimuth_max_deg: float = 90.0,
) -> np.ndarray:
    """Convert a generated polar image into Gx3 xyz points.

    This mirrors the original Radar-Diffusion post-processing. The generated
    points are planar with z=0 because the pretrained model predicts a 2D
    range-azimuth image rather than native 3D geometry.
    """

    image = np.asarray(polar_image)
    if image.ndim == 3 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 2:
        raise ValueError(f"polar_image must have shape HxW or 1xHxW, got {image.shape}")
    if max_range <= 0:
        raise ValueError("max_range must be positive")
    if azimuth_max_deg <= azimuth_min_deg:
        raise ValueError("azimuth_max_deg must be greater than azimuth_min_deg")
    if image.size and not np.isfinite(image).all():
        raise ValueError("polar_image contains NaN or Inf")

    rows, cols = np.where(image > generated_threshold)
    if rows.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    height, width = image.shape
    ranges = (height - rows.astype(np.float32)) / float(height) * float(max_range)
    azimuth_deg = float(azimuth_max_deg) - (
        cols.astype(np.float32) / float(width)
    ) * (float(azimuth_max_deg) - float(azimuth_min_deg))
    azimuth_rad = np.deg2rad(azimuth_deg)

    x = ranges * np.cos(azimuth_rad)
    y = ranges * np.sin(azimuth_rad)
    z = np.zeros_like(x)
    return np.column_stack([x, y, z]).astype(np.float32)


def diffusion_sample_to_uint8_image(sample: np.ndarray) -> np.ndarray:
    """Convert a single diffusion sample to uint8 using the original script rule."""

    arr = np.asarray(sample, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"sample must have shape HxW or 1xHxW, got {arr.shape}")
    # Keep compatibility with image_sample_radar.py: sample * 255, then clamp.
    return np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
