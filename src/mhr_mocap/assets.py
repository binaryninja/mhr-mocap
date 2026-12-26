"""Asset and checkpoint discovery for mhr-mocap.

Zero SMPL-X or MANO registration files required.

Resolution order for checkpoints:
  1. Explicit `root` argument passed to `Assets(root=...)`
  2. `MHR_MOCAP_CHECKPOINT_DIR` environment variable
  3. `MOCAP_CHECKPOINT_DIR` or `EXMR_CHECKPOINT_DIR` environment variable
  4. `<MHR_MOCAP_CACHE_DIR>/checkpoints` (default `~/.cache/mhr-mocap/checkpoints`)
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path


def default_cache_dir() -> Path:
    env = os.environ.get("MHR_MOCAP_CACHE_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return (base / "mhr-mocap").resolve()


def gpu_vram_gb(device: str | object = "cuda") -> float | None:
    """Return usable CUDA VRAM budget in GiB for `device` (respects `MHR_MOCAP_VRAM_GB` override)."""
    env = os.environ.get("MHR_MOCAP_VRAM_GB", "").strip()
    if env:
        try:
            return max(1.0, float(env))
        except ValueError:
            pass
    try:
        import torch
    except ImportError:
        return None
    dev = device if isinstance(device, torch.device) else torch.device(str(device))
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    free_b, total_b = torch.cuda.mem_get_info(idx)
    alloc_b = torch.cuda.memory_allocated(idx)
    usable_b = min(total_b, free_b + alloc_b)
    return float(usable_b) / float(1024**3)


def has_native_bf16(device: str | object = "cuda") -> bool:
    """Return True only when `device` is a CUDA GPU with native hardware BF16 (SM >= 8.0).

    PyTorch's `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`, which
    returns True on Turing (SM 7.5: RTX 2060/2080 Ti) and silently runs software-emulated BF16
    5-20x slower than native FP16 Tensor Cores.
    """
    try:
        import torch
    except ImportError:
        return False
    dev = device if isinstance(device, torch.device) else torch.device(str(device))
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    major, _ = torch.cuda.get_device_capability(idx)
    return major >= 8


def resolve_checkpoint_dir(root: Path | str | None = None) -> Path:
    if root is not None:
        return Path(root).expanduser().resolve()
    for var in ("MHR_MOCAP_CHECKPOINT_DIR", "MOCAP_CHECKPOINT_DIR", "EXMR_CHECKPOINT_DIR"):
        val = os.environ.get(var, "").strip()
        if val:
            return Path(val).expanduser().resolve()
    return (default_cache_dir() / "checkpoints").resolve()


def resolve_sam3db_repo(repo: Path | str | None = None) -> Path | None:
    """Resolve `sam-3d-body` source directory, or return None if installed as a Python package."""
    if repo is not None:
        return Path(repo).expanduser().resolve()
    env = os.environ.get("SAM_3D_BODY_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    cached = default_cache_dir() / "third_party" / "sam-3d-body"
    if (cached / "sam_3d_body").is_dir():
        return cached.resolve()
    # If sam_3d_body is already installed in site-packages, no extra sys.path entry is needed.
    if importlib.util.find_spec("sam_3d_body") is not None:
        return None
    return cached.resolve()


@dataclass
class Assets:
    root: Path | None = None
    sam3db_repo: Path | None = None

    def __post_init__(self) -> None:
        self.root = resolve_checkpoint_dir(self.root)
        self.sam3db_repo = resolve_sam3db_repo(self.sam3db_repo)

    def yolo(self, detector: str = "yolo11x") -> Path:
        p = self.root / "yolo" / f"{detector}.pt"
        if p.is_file():
            return p
        fallback = self.root / "yolo" / "yolo11m.pt"
        return fallback if fallback.is_file() else p

    @property
    def sapiens2(self) -> Path:
        return self.root / "sapiens2" / "sapiens2_1b_pose.safetensors"

    @property
    def sam_3d_body(self) -> Path:
        return self.root / "sam-3d-body-dinov3"

    @property
    def mhr_model(self) -> Path:
        return self.sam_3d_body / "assets" / "mhr_model.pt"

    def sam3db_available(self) -> bool:
        if importlib.util.find_spec("sam_3d_body") is not None:
            return True
        return self.sam3db_repo is not None and (self.sam3db_repo / "sam_3d_body").is_dir()

    def check(self, detector: str = "fasterrcnn_v2", pose_backend: str = "sapiens2") -> None:
        from mhr_mocap.tracker import LEGACY_YOLO_DETECTORS

        required: dict[str, Path] = {
            "SAM 3D Body checkpoint": self.sam_3d_body / "model.ckpt",
            "SAM 3D Body config": self.sam_3d_body / "model_config.yaml",
            "MHR body model": self.mhr_model,
        }
        if detector in LEGACY_YOLO_DETECTORS:
            required["YOLO person detector (optional legacy)"] = self.yolo(detector)
        if pose_backend == "sapiens2":
            required["Sapiens2-1B pose weights"] = self.sapiens2
        else:
            raise ValueError(f"Unsupported pose_backend: {pose_backend}")

        missing = [f"  - {k}: {v}" for k, v in required.items() if not v.exists()]
        if detector in ("fasterrcnn_v2", "fasterrcnn_v2_fast", "fcos") and importlib.util.find_spec("torchvision") is None:
            missing.append("  - torchvision Python package (required for default permissive detector)")
        if detector in ("rtdetrv2_r50", "rtdetrv2_r101") and importlib.util.find_spec("transformers") is None:
            missing.append("  - transformers Python package (required for RT-DETRv2 detector)")
        if detector in LEGACY_YOLO_DETECTORS and importlib.util.find_spec("ultralytics") is None:
            missing.append("  - ultralytics Python package (required for legacy YOLO detector)")
        if not self.sam3db_available():
            missing.append(f"  - SAM 3D Body package/repo: {self.sam3db_repo}")
        if missing:
            raise FileNotFoundError(
                "Missing required local model assets:\n"
                + "\n".join(missing)
                + "\n\nRun `mhr-mocap download` or set MHR_MOCAP_CHECKPOINT_DIR."
            )
