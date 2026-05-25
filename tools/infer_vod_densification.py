import argparse
import sys
import types
from pathlib import Path

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
CM_ROOT = REPO_ROOT / "diffusion_consistency_radar"
if str(CM_ROOT) not in sys.path:
    sys.path.insert(0, str(CM_ROOT))

from cm.radar_image_utils import (  # noqa: E402
    diffusion_sample_to_uint8_image,
    polar_image_to_xyz,
    radar_points_to_polar_image,
)
from cm.radar_point_utils import (  # noqa: E402
    inherit_doppler_rcs_from_raw,
    merge_raw_and_generated,
    save_enhanced_point_cloud,
)
from cm.vod_radar_lidar_dataset import VoDRadarLidarDataset  # noqa: E402


try:
    import torch as th
except ImportError:
    th = None


def log(message):
    print(message, flush=True)


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def array_summary(name, arr):
    arr = np.asarray(arr)
    if arr.size == 0:
        return f"{name}_shape={arr.shape} {name}_empty=True"
    return (
        f"{name}_shape={arr.shape} "
        f"{name}_min={float(np.min(arr)):.6f} "
        f"{name}_max={float(np.max(arr)):.6f} "
        f"{name}_mean={float(np.mean(arr)):.6f}"
    )


def check_points(name, points, cols):
    if points.ndim != 2 or points.shape[1] != cols:
        raise AssertionError(f"{name} must have shape Nx{cols}, got {points.shape}")
    if points.size and not np.isfinite(points).all():
        raise AssertionError(f"{name} contains NaN or Inf")


def resolve_optional_path(path_value, config_path):
    if not path_value:
        return None
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    config_relative = Path(config_path).resolve().parent / path
    if config_relative.exists():
        return config_relative
    return REPO_ROOT / path


def require_torch():
    if th is None:
        raise ImportError(
            "tools/infer_vod_densification.py requires PyTorch. "
            "Activate the Radar-Diffusion environment before running inference."
        )


def check_checkpoint_file(model_path):
    if model_path.stat().st_size < 1024:
        with open(model_path, "rb") as f:
            header = f.read(128)
        if header.startswith(b"version https://git-lfs.github.com/spec"):
            raise RuntimeError(
                f"Checkpoint is still a Git LFS pointer, not model weights: {model_path}. "
                "Run `git lfs pull` in the repository before inference."
            )


def install_single_process_dist_stub():
    """Avoid importing mpi4py for this single-process inference bridge.

    The upstream diffusion module imports cm.dist_util at module import time,
    but the sampling path used here only needs a device helper. Importing the
    original dist_util can block on MPI initialization in local WSL runs.
    """

    if "cm.dist_util" in sys.modules:
        return
    dist_stub = types.ModuleType("cm.dist_util")

    def dev():
        return th.device("cuda" if th.cuda.is_available() else "cpu")

    dist_stub.dev = dev
    sys.modules["cm.dist_util"] = dist_stub


def install_inference_lpips_stub():
    """Avoid downloading LPIPS weights during inference-only model creation."""

    import piq

    if getattr(piq, "_hsdiff_inference_lpips_stub", False):
        return

    class InferenceOnlyLPIPS(th.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, *args, **kwargs):
            raise RuntimeError("LPIPS loss is disabled in inference-only mode.")

    piq.LPIPS = InferenceOnlyLPIPS
    piq._hsdiff_inference_lpips_stub = True


def build_dataset(cfg):
    return VoDRadarLidarDataset(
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


def build_model(cfg, device):
    inference_cfg = cfg.get("inference", {})
    model_path = resolve_optional_path(inference_cfg.get("model_path"), inference_cfg.get("config_path", "."))
    if model_path is None:
        raise ValueError("inference.model_path must be set in the config or passed with --model_path")
    log(f"model_path={model_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    log(f"checkpoint_file_size_bytes={model_path.stat().st_size}")
    check_checkpoint_file(model_path)

    log("model creation start")
    log("model import start")
    install_single_process_dist_stub()
    install_inference_lpips_stub()
    from cm.script_util_cond import create_model_and_diffusion, model_and_diffusion_defaults
    log("model import finished")

    training_mode = inference_cfg.get("training_mode", "edm")
    distillation = "consistency" in training_mode

    log("model defaults start")
    model_cfg = model_and_diffusion_defaults()
    log("model defaults finished")
    model_cfg.update(
        {
            "image_size": int(inference_cfg.get("image_size", 128)),
            "num_channels": int(inference_cfg.get("num_channels", 64)),
            "num_heads": int(inference_cfg.get("num_heads", 4)),
            "num_res_blocks": int(inference_cfg.get("num_res_blocks", 3)),
            "attention_resolutions": inference_cfg.get("attention_resolutions", "32,16,8"),
            "resblock_updown": bool(inference_cfg.get("resblock_updown", True)),
            "use_fp16": bool(inference_cfg.get("use_fp16", False)),
            "use_scale_shift_norm": bool(inference_cfg.get("use_scale_shift_norm", True)),
            "dropout": float(inference_cfg.get("dropout", 0.0)),
            "weight_schedule": inference_cfg.get("weight_schedule", "karras"),
            "in_ch": 2,
            "out_ch": 1,
            "class_cond": False,
        }
    )
    model_cfg.update(cfg.get("model", {}))

    log(
        "create_model_and_diffusion start "
        f"image_size={model_cfg['image_size']} in_ch={model_cfg['in_ch']} "
        f"out_ch={model_cfg['out_ch']} num_channels={model_cfg['num_channels']} "
        f"num_res_blocks={model_cfg['num_res_blocks']}"
    )
    model, diffusion = create_model_and_diffusion(**model_cfg, distillation=distillation)
    log("create_model_and_diffusion finished")
    log("model creation finished")

    log("checkpoint loading start")
    state = th.load(model_path, map_location="cpu")
    if isinstance(state, dict):
        state = state.get("state_dict", state.get("model_state_dict", state))
    model.load_state_dict(state)
    log("checkpoint loading finished")
    model.to(device)
    if model_cfg.get("use_fp16", False):
        model.convert_to_fp16()
    model.eval()
    return model, diffusion, model_cfg


def sample_generated_image(model, diffusion, radar_condition, inference_cfg, device):
    from cm.karras_diffusion import karras_sample

    steps = int(inference_cfg.get("steps", 40))
    sampler = inference_cfg.get("sampler", "heun")
    sigma_min = float(inference_cfg.get("sigma_min", 0.002))
    sigma_max = float(inference_cfg.get("sigma_max", 80.0))

    with th.no_grad():
        sample = karras_sample(
            diffusion=diffusion,
            model=model,
            shape=tuple(radar_condition.shape),
            steps=steps,
            model_kwargs={"y": radar_condition},
            device=device,
            clip_denoised=bool(inference_cfg.get("clip_denoised", True)),
            sampler=sampler,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            s_churn=float(inference_cfg.get("s_churn", 0.0)),
            s_tmin=float(inference_cfg.get("s_tmin", 0.0)),
            s_tmax=float(inference_cfg.get("s_tmax", float("inf"))),
            s_noise=float(inference_cfg.get("s_noise", 1.0)),
        )
    return diffusion_sample_to_uint8_image(sample[0].detach().cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description="Run VoD radar densification inference and export Kx5 clouds.")
    parser.add_argument("--config", required=True, help="Path to configs/vod_densification.yaml")
    parser.add_argument("--output_dir", required=True, help="Directory for enhanced .npy and .txt outputs")
    parser.add_argument("--max_samples", type=int, default=3)
    parser.add_argument("--model_path", default=None, help="Optional checkpoint override")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true", help="Print extra diagnostic messages")
    args = parser.parse_args()

    log(f"config_path={args.config}")
    log(f"output_dir={args.output_dir}")
    if args.debug:
        log("debug=True")
    require_torch()

    cfg = load_config(args.config)
    log("config loaded")
    cfg.setdefault("inference", {})
    cfg["inference"]["config_path"] = args.config
    if args.model_path:
        cfg["inference"]["model_path"] = args.model_path

    inference_cfg = cfg.get("inference", {})
    inheritance_cfg = cfg.get("inheritance", {})
    image_size = int(inference_cfg.get("image_size", 128))
    batch_size = int(inference_cfg.get("batch_size", 1))
    if batch_size != 1:
        raise ValueError("This prototype inference bridge currently supports batch_size=1 only.")

    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    log(f"selected_device={device}")
    np.random.seed(args.seed)
    th.manual_seed(args.seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(args.seed)

    log("dataset initialization start")
    dataset = build_dataset(cfg)
    log(f"dataset loaded dataset_size={len(dataset)}")
    model, diffusion, _ = build_model(cfg, device)

    max_samples = len(dataset) if args.max_samples <= 0 else min(args.max_samples, len(dataset))
    output_dir = Path(args.output_dir)
    npy_dir = output_dir / "npy"
    txt_dir = output_dir / "txt"

    max_range = float(inference_cfg.get("max_range", 16.0))
    azimuth_min_deg = float(
        inference_cfg.get("azimuth_min_deg", cfg.get("radar_fov", {}).get("azimuth_min_deg", -90.0))
    )
    azimuth_max_deg = float(
        inference_cfg.get("azimuth_max_deg", cfg.get("radar_fov", {}).get("azimuth_max_deg", 90.0))
    )
    generated_threshold = float(inference_cfg.get("generated_threshold", 64.0))
    knn_k = int(inheritance_cfg.get("knn_k", cfg.get("knn_k", 5)))
    knn_sigma = float(inheritance_cfg.get("knn_sigma", cfg.get("knn_sigma", 1.5)))
    knn_max_radius = float(inheritance_cfg.get("knn_max_radius", cfg.get("knn_max_radius", 3.0)))

    log(
        "sampling_config image_size={image_size} max_range={max_range} "
        "steps={steps} sampler={sampler} azimuth=[{az_min},{az_max}] "
        "threshold={threshold}".format(
            image_size=image_size,
            max_range=max_range,
            steps=inference_cfg.get("steps", 40),
            sampler=inference_cfg.get("sampler", "heun"),
            az_min=azimuth_min_deg,
            az_max=azimuth_max_deg,
            threshold=generated_threshold,
        )
    )
    log(
        "inheritance_params knn_k={knn_k} knn_sigma={knn_sigma} knn_max_radius={knn_max_radius}".format(
            knn_k=knn_k,
            knn_sigma=knn_sigma,
            knn_max_radius=knn_max_radius,
        )
    )

    for index in range(max_samples):
        sample = dataset[index]
        frame_id = sample["frame_id"]
        log(f"sample_start index={index} frame_id={frame_id}")
        raw_radar = sample["radar"]
        check_points("raw_radar", raw_radar, 5)
        log(f"raw_radar_shape={raw_radar.shape}")

        condition_np = radar_points_to_polar_image(
            raw_radar,
            image_size=image_size,
            max_range=max_range,
            azimuth_min_deg=azimuth_min_deg,
            azimuth_max_deg=azimuth_max_deg,
        )
        log(array_summary("polar_condition", condition_np))
        condition = th.from_numpy(condition_np).unsqueeze(0).to(device)
        log(f"sampling start frame_id={frame_id}")
        generated_image = sample_generated_image(model, diffusion, condition, inference_cfg, device)
        log(f"sampling finished frame_id={frame_id}")
        log(array_summary("generated_image", generated_image))
        generated_xyz = polar_image_to_xyz(
            generated_image,
            generated_threshold=generated_threshold,
            max_range=max_range,
            azimuth_min_deg=azimuth_min_deg,
            azimuth_max_deg=azimuth_max_deg,
        )
        check_points("generated_xyz", generated_xyz, 3)
        log(f"generated_xyz_count={generated_xyz.shape[0]}")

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
        log(f"valid_generated_count={generated_points.shape[0]}")
        log(f"enhanced_count={enhanced.shape[0]}")

        npy_path = npy_dir / f"{frame_id}.npy"
        txt_path = txt_dir / f"{frame_id}.txt"
        save_enhanced_point_cloud(enhanced, npy_path)
        save_enhanced_point_cloud(enhanced, txt_path)

        log(
            "frame_id={frame_id} raw_count={raw_count} generated_xyz_count={generated_xyz_count} "
            "valid_generated_count={valid_generated_count} enhanced_count={enhanced_count} "
            "npy={npy_path} txt={txt_path}".format(
                frame_id=frame_id,
                raw_count=raw_radar.shape[0],
                generated_xyz_count=generated_xyz.shape[0],
                valid_generated_count=generated_points.shape[0],
                enhanced_count=enhanced.shape[0],
                npy_path=npy_path,
                txt_path=txt_path,
            )
        )
        log(f"output_paths npy={npy_path} txt={txt_path}")

    log("VoD densification inference export complete.")


if __name__ == "__main__":
    main()
