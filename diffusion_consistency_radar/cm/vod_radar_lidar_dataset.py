import math
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Union

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch = None

    class Dataset:
        pass


RADAR_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("rcs", "<f4"),
        ("vel", "<f4"),
        ("vel_comp", "<f4"),
        ("time", "<f4"),
    ]
)


DEFAULT_RADAR_FOV = {
    "r_min": 0.0,
    "r_max": 120.0,
    "azimuth_min_deg": -90.0,
    "azimuth_max_deg": 90.0,
    "elevation_min_deg": -30.0,
    "elevation_max_deg": 30.0,
}


def _as_path(path: Union[str, Path], root: Optional[Union[str, Path]] = None) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute() or root is None:
        return path
    return Path(root).expanduser() / path


def _read_split_file(split_file: Union[str, Path]) -> Sequence[str]:
    with open(split_file, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def _matrix_from_values(values: Iterable[float], rows: int, cols: int) -> np.ndarray:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size != rows * cols:
        raise ValueError(f"Expected {rows * cols} calibration values, got {arr.size}")
    return arr.reshape(rows, cols)


def load_calibration(calib_path: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Load a KITTI/VoD-style calibration text file.

    The current VoD release stores calibration lines such as:
    `Tr_velo_to_cam: r11 r12 ... tx ...`.
    This function intentionally returns a dictionary of matrices so future
    dataset-specific parsers can be added without changing the dataset API.
    """

    calib_path = Path(calib_path)
    if not calib_path.exists():
        raise FileNotFoundError(f"Calibration file not found: {calib_path}")

    calibration = {}
    with open(calib_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            value = value.strip()
            if not value:
                continue
            values = [float(x) for x in value.split()]
            if key == "R0_rect":
                mat = np.eye(4, dtype=np.float64)
                mat[:3, :3] = _matrix_from_values(values, 3, 3)
                calibration[key] = mat
            elif len(values) == 12:
                mat = np.eye(4, dtype=np.float64)
                mat[:3, :] = _matrix_from_values(values, 3, 4)
                calibration[key] = mat
            elif len(values) == 16:
                calibration[key] = _matrix_from_values(values, 4, 4)
            else:
                calibration[key] = np.asarray(values, dtype=np.float64)
    return calibration


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous transform to Nx3 points."""

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected Nx3 points, got shape {points.shape}")
    if points.shape[0] == 0:
        return points.astype(np.float32)
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform, got shape {T.shape}")
    hom = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    return (hom @ T.T)[:, :3].astype(np.float32)


def radar_fov_mask(points_xyz: np.ndarray, radar_fov: Dict[str, float]) -> np.ndarray:
    points_xyz = np.asarray(points_xyz)
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError(f"Expected Nx3 points, got shape {points_xyz.shape}")
    if points_xyz.shape[0] == 0:
        return np.zeros((0,), dtype=bool)

    cfg = {**DEFAULT_RADAR_FOV, **(radar_fov or {})}
    x, y, z = points_xyz[:, 0], points_xyz[:, 1], points_xyz[:, 2]
    r = np.linalg.norm(points_xyz, axis=1)
    horizontal = np.linalg.norm(points_xyz[:, :2], axis=1)
    azimuth = np.rad2deg(np.arctan2(y, x))
    elevation = np.rad2deg(np.arctan2(z, np.maximum(horizontal, 1.0e-12)))

    return (
        (r >= float(cfg["r_min"]))
        & (r <= float(cfg["r_max"]))
        & (azimuth >= float(cfg["azimuth_min_deg"]))
        & (azimuth <= float(cfg["azimuth_max_deg"]))
        & (elevation >= float(cfg["elevation_min_deg"]))
        & (elevation <= float(cfg["elevation_max_deg"]))
    )


def crop_by_radar_fov(points_xyz: np.ndarray, radar_fov: Dict[str, float]) -> np.ndarray:
    return points_xyz[radar_fov_mask(points_xyz, radar_fov)]


def voxel_downsample_points(points_xyz: np.ndarray, voxel_size: float) -> np.ndarray:
    """Voxel-grid downsample Nx3 points by replacing each occupied voxel with its centroid."""

    points_xyz = np.asarray(points_xyz, dtype=np.float32)
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError(f"Expected Nx3 points, got shape {points_xyz.shape}")
    if points_xyz.shape[0] == 0 or voxel_size <= 0:
        return points_xyz

    voxel_indices = np.floor(points_xyz / float(voxel_size)).astype(np.int64)
    unique_voxels, inverse = np.unique(voxel_indices, axis=0, return_inverse=True)
    downsampled = np.zeros((unique_voxels.shape[0], 3), dtype=np.float64)
    np.add.at(downsampled, inverse, points_xyz)
    counts = np.bincount(inverse).astype(np.float64)
    downsampled /= counts[:, None]
    return downsampled.astype(np.float32)


class VoDRadarLidarDataset(Dataset):
    """View-of-Delft radar-LiDAR dataset for radar-native densification.

    Radar frames are returned as Nx5 `[x, y, z, doppler, rcs]`.
    LiDAR reference points are returned as Mx3 `[x, y, z]`, transformed into
    the requested frame and cropped by the radar FOV.
    """

    def __init__(
        self,
        dataset_root: Union[str, Path],
        radar_dir: Union[str, Path],
        lidar_dir: Union[str, Path],
        calib_path: Optional[Union[str, Path]] = None,
        split_file: Optional[Union[str, Path]] = None,
        frame_ids: Optional[Sequence[str]] = None,
        output_frame: str = "radar",
        radar_fov: Optional[Dict[str, float]] = None,
        lidar_ref_voxel_size: float = 0.0,
        return_torch: bool = False,
    ):
        self.dataset_root = Path(dataset_root).expanduser()
        self.radar_dir = _as_path(radar_dir, self.dataset_root)
        self.lidar_dir = _as_path(lidar_dir, self.dataset_root)
        self.calib_path = _as_path(calib_path, self.dataset_root) if calib_path else self.dataset_root
        self.output_frame = output_frame
        self.radar_fov = {**DEFAULT_RADAR_FOV, **(radar_fov or {})}
        self.lidar_ref_voxel_size = float(lidar_ref_voxel_size)
        self.return_torch = return_torch

        if self.output_frame not in {"radar", "body"}:
            raise ValueError(f"Unsupported output_frame={self.output_frame!r}; expected 'radar' or 'body'")
        if self.output_frame == "body":
            raise NotImplementedError("output_frame='body' is reserved for future shearer/body-frame calibration.")

        if frame_ids is not None:
            self.frame_ids = [str(x).zfill(5) for x in frame_ids]
        elif split_file is not None:
            self.frame_ids = [str(x).zfill(5) for x in _read_split_file(_as_path(split_file))]
        else:
            radar_ids = {p.stem for p in self.radar_dir.glob("*.bin")}
            lidar_ids = {p.stem for p in self.lidar_dir.glob("*.bin")}
            self.frame_ids = sorted(radar_ids & lidar_ids)

        if not self.frame_ids:
            raise RuntimeError("No synchronized radar/LiDAR frames found.")

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, index: int) -> Dict[str, object]:
        frame_id = self.frame_ids[index]
        radar = self._load_radar(frame_id)
        lidar = self._load_lidar(frame_id)

        T_lidar_to_radar = self._lidar_to_radar_transform(frame_id)
        lidar_ref = transform_points(lidar, T_lidar_to_radar)
        lidar_ref = crop_by_radar_fov(lidar_ref, self.radar_fov).astype(np.float32)
        num_lidar_after_fov = int(lidar_ref.shape[0])
        lidar_ref = voxel_downsample_points(lidar_ref, self.lidar_ref_voxel_size)

        self._check_finite("radar", radar, expected_cols=5)
        self._check_finite("lidar_ref", lidar_ref, expected_cols=3)
        if self.lidar_ref_voxel_size > 0 and lidar_ref.shape[0] > num_lidar_after_fov:
            raise ValueError("LiDAR voxel downsampling increased point count unexpectedly.")

        metadata = {
            "radar_path": str(self.radar_dir / f"{frame_id}.bin"),
            "lidar_path": str(self.lidar_dir / f"{frame_id}.bin"),
            "output_frame": self.output_frame,
            "radar_fov": dict(self.radar_fov),
            "lidar_ref_voxel_size": self.lidar_ref_voxel_size,
            "num_lidar_before_fov": int(lidar.shape[0]),
            "num_lidar_after_fov": num_lidar_after_fov,
            "num_lidar_after_downsample": int(lidar_ref.shape[0]),
        }

        if self.return_torch:
            if torch is None:
                raise ImportError("return_torch=True requires PyTorch to be installed.")
            radar_out = torch.from_numpy(radar)
            lidar_out = torch.from_numpy(lidar_ref)
        else:
            radar_out = radar
            lidar_out = lidar_ref

        return {
            "radar": radar_out,
            "lidar_ref": lidar_out,
            "frame_id": frame_id,
            "metadata": metadata,
        }

    def _load_radar(self, frame_id: str) -> np.ndarray:
        path = self.radar_dir / f"{frame_id}.bin"
        if not path.exists():
            raise FileNotFoundError(f"Radar file not found: {path}")
        arr = np.fromfile(path, dtype=RADAR_DTYPE)
        if arr.size == 0:
            return np.empty((0, 5), dtype=np.float32)
        radar = np.column_stack([arr["x"], arr["y"], arr["z"], arr["vel"], arr["rcs"]])
        return radar.astype(np.float32)

    def _load_lidar(self, frame_id: str) -> np.ndarray:
        path = self.lidar_dir / f"{frame_id}.bin"
        if not path.exists():
            raise FileNotFoundError(f"LiDAR file not found: {path}")
        arr = np.fromfile(path, dtype="<f4")
        if arr.size == 0:
            return np.empty((0, 3), dtype=np.float32)
        if arr.size % 4 != 0:
            raise ValueError(f"LiDAR file does not contain float32 x/y/z/intensity tuples: {path}")
        return arr.reshape(-1, 4)[:, :3].astype(np.float32)

    def _calib_file(self, sensor: str, frame_id: str) -> Optional[Path]:
        candidates = [
            self.calib_path / sensor / "training" / "calib" / f"{frame_id}.txt",
            self.calib_path / sensor / "calib" / f"{frame_id}.txt",
            self.calib_path / sensor / f"{frame_id}.txt",
            self.calib_path / f"{frame_id}.txt",
        ]
        sensor_dir = self.radar_dir if sensor == "radar" else self.lidar_dir
        candidates.append(sensor_dir.parent / "calib" / f"{frame_id}.txt")
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _lidar_to_radar_transform(self, frame_id: str) -> np.ndarray:
        radar_calib_file = self._calib_file("radar", frame_id)
        lidar_calib_file = self._calib_file("lidar", frame_id)
        if radar_calib_file is None or lidar_calib_file is None:
            return np.eye(4, dtype=np.float64)

        radar_calib = load_calibration(radar_calib_file)
        lidar_calib = load_calibration(lidar_calib_file)
        T_radar_to_cam = radar_calib.get("Tr_velo_to_cam")
        T_lidar_to_cam = lidar_calib.get("Tr_velo_to_cam")
        if T_radar_to_cam is None or T_lidar_to_cam is None:
            return np.eye(4, dtype=np.float64)
        return np.linalg.inv(T_radar_to_cam) @ T_lidar_to_cam

    @staticmethod
    def _check_finite(name: str, arr: np.ndarray, expected_cols: int) -> None:
        if arr.ndim != 2 or arr.shape[1] != expected_cols:
            raise ValueError(f"{name} must have shape Nx{expected_cols}, got {arr.shape}")
        if arr.size and not np.isfinite(arr).all():
            raise ValueError(f"{name} contains NaN or Inf")
