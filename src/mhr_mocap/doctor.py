"""Preflight environment, GPU, binary, and checkpoint diagnostics (`mhr-mocap doctor`)."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import sys
from pathlib import Path

from mhr_mocap import __version__
from mhr_mocap.assets import Assets


def _pkg_version(mod_name: str, dist_name: str | None = None) -> str | None:
    if importlib.util.find_spec(mod_name) is None:
        return None
    import importlib.metadata as md

    try:
        return md.version(dist_name or mod_name)
    except md.PackageNotFoundError:
        return "installed"


def run_doctor(assets: Assets | None = None) -> dict:
    """Inspect runtime environment, CUDA GPU, binaries, Python packages, and model assets."""
    assets = assets or Assets()
    errors: list[str] = []
    warnings: list[str] = []

    # GPU / PyTorch check
    gpu_info: dict = {"cuda_available": False, "torch_version": None, "devices": []}
    if importlib.util.find_spec("torch") is not None:
        import torch

        gpu_info["torch_version"] = torch.__version__
        gpu_info["cuda_version"] = torch.version.cuda
        gpu_info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                free_b, total_b = torch.cuda.mem_get_info(i)
                gpu_info["devices"].append(
                    {
                        "index": i,
                        "name": torch.cuda.get_device_name(i),
                        "vram_total_mb": round(total_b / (1024 * 1024)),
                        "vram_free_mb": round(free_b / (1024 * 1024)),
                    }
                )
        else:
            warnings.append("CUDA GPU not available; full pipeline requires an NVIDIA CUDA GPU.")
    else:
        errors.append("PyTorch is not installed.")

    # System binaries
    binaries = {
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "blender": shutil.which("blender"),
    }
    for req_bin in ("ffmpeg", "ffprobe"):
        if not binaries[req_bin]:
            errors.append(f"Required system binary missing from PATH: {req_bin}")

    # Python dependencies (100% permissive defaults; zero AGPL required)
    required_pkgs = {
        "numpy": _pkg_version("numpy"),
        "scipy": _pkg_version("scipy"),
        "cv2": _pkg_version("cv2", "opencv-python-headless") or _pkg_version("cv2", "opencv-python"),
        "torchvision": _pkg_version("torchvision"),
        "safetensors": _pkg_version("safetensors"),
        "pycolmap": _pkg_version("pycolmap"),
        "roma": _pkg_version("roma"),
        "sapiens": _pkg_version("sapiens"),
        "huggingface_hub": _pkg_version("huggingface_hub", "huggingface-hub"),
    }
    optional_pkgs = {
        "nvdiffrast": _pkg_version("nvdiffrast"),
        "transformers": _pkg_version("transformers"),
        "ultralytics": _pkg_version("ultralytics"),
        "fastapi": _pkg_version("fastapi"),
        "uvicorn": _pkg_version("uvicorn"),
    }
    for name, ver in required_pkgs.items():
        if ver is None:
            errors.append(f"Required Python package not installed: {name}")
    if optional_pkgs["nvdiffrast"] is None:
        warnings.append("Optional package `nvdiffrast` not installed (--no-render mode still works).")

    # Vendored MoGe-2 check
    moge_pkg = Path(__file__).resolve().parent / "third_party" / "moge_pkg" / "moge"
    moge_ok = moge_pkg.is_dir()
    if not moge_ok:
        warnings.append("Vendored MoGe-2 package not found; auto-FOV and scene floor prior disabled.")

    # Checkpoint files (default detector is torchvision Faster R-CNN v2 cached automatically in torch hub)
    ckpts = {
        "sapiens2_1b": assets.sapiens2,
        "sam3db_ckpt": assets.sam_3d_body / "model.ckpt",
        "sam3db_cfg": assets.sam_3d_body / "model_config.yaml",
        "mhr_model": assets.mhr_model,
    }
    ckpt_status = {}
    for k, p in ckpts.items():
        exists = p.is_file()
        ckpt_status[k] = {
            "path": str(p),
            "exists": exists,
            "size_mb": round(p.stat().st_size / (1024 * 1024), 1) if exists else 0.0,
        }
    for req_k in ("sapiens2_1b", "sam3db_ckpt", "sam3db_cfg", "mhr_model"):
        if not ckpt_status[req_k]["exists"]:
            errors.append(f"Missing checkpoint `{req_k}` at {ckpt_status[req_k]['path']}")

    sam3db_code_ok = assets.sam3db_available()
    if not sam3db_code_ok:
        errors.append(f"SAM 3D Body Python package/repo not found ({assets.sam3db_repo})")

    return {
        "version": __version__,
        "ready": len(errors) == 0,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu": gpu_info,
        "binaries": binaries,
        "packages": {"required": required_pkgs, "optional": optional_pkgs, "moge_vendored": moge_ok},
        "assets": {
            "checkpoint_dir": str(assets.root),
            "sam3db_repo": str(assets.sam3db_repo) if assets.sam3db_repo else "site-packages",
            "sam3db_code_ok": sam3db_code_ok,
            "checkpoints": ckpt_status,
        },
        "warnings": warnings,
        "errors": errors,
    }
