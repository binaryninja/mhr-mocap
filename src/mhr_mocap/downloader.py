"""Self-contained model downloader with pinned revisions and SHA-256 verification."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

from mhr_mocap.assets import Assets, default_cache_dir

log = logging.getLogger("mhr_mocap.downloader")

SAPIENS2_REPO = "facebook/sapiens2-pose-1b"
SAPIENS2_REV = "f5fed8b97b99698d5eea1d14ff0855d0b4c3f000"
SAM3D_REPO = "facebook/sam-3d-body-dinov3"
SAM3D_REV = "11aaa346c7204874a1cbafe3d39a979080b2c55a"
MOGE2_REPO = "microsoft/moge-2-vitl-normal"
SAM3D_GIT_URL = "https://github.com/facebookresearch/sam-3d-body.git"
YOLO_BASE_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/{}"

SHA256: dict[str, str] = {
    "yolo/yolo11m.pt": "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95",
    "yolo/yolo11x.pt": "7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24",
    "sapiens2/sapiens2_1b_pose.safetensors": "2dab7014a17e99e460c18817325a71dd7a81ce48d87027f01c2ee7d7b3af969f",
    "sam-3d-body-dinov3/model.ckpt": "b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf",
    "sam-3d-body-dinov3/model_config.yaml": "1012fc3f39cb5e90e3f8fbadf7bded31604bfafdce0321d17a7c1a2d3f08b88d",
    "sam-3d-body-dinov3/assets/mhr_model.pt": "352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc",
}

ALL_COMPONENTS = ("detector", "sapiens2", "sam3db", "moge2", "sam3db_repo")
OPTIONAL_COMPONENTS = ("yolo11x", "yolo11m", "fasterrcnn_v2")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _verify_or_skip(path: Path, rel_key: str, verify: bool) -> bool:
    if not path.is_file():
        return False
    expected = SHA256.get(rel_key)
    if verify and expected:
        actual = sha256_file(path)
        if actual != expected:
            log.warning("SHA-256 mismatch for %s (expected %s, got %s); re-downloading.", path, expected[:12], actual[:12])
            return False
    return True


def _download_url(url: str, dst: Path, rel_key: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    log.info("Downloading %s -> %s", url, dst)
    urllib.request.urlretrieve(url, tmp)
    expected = SHA256.get(rel_key)
    if expected:
        actual = sha256_file(tmp)
        if actual != expected:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 verification failed for {dst}: expected {expected}, got {actual}")
    os.replace(tmp, dst)


def _download_hf_file(repo_id: str, filename: str, revision: str, dst: Path, rel_key: str) -> None:
    from huggingface_hub import hf_hub_download

    dst.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s/%s@%s -> %s", repo_id, filename, revision[:8], dst)
    try:
        cached = Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))
    except Exception as exc:
        if "401" in str(exc) or "403" in str(exc) or "gated" in str(exc).lower():
            raise RuntimeError(
                f"Access denied for gated HuggingFace repo `{repo_id}`. "
                f"Request access at https://huggingface.co/{repo_id} and run `huggingface-cli login` (or set HF_TOKEN)."
            ) from exc
        raise
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(cached, tmp)
    expected = SHA256.get(rel_key)
    if expected:
        actual = sha256_file(tmp)
        if actual != expected:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 verification failed for {dst}: expected {expected}, got {actual}")
    os.replace(tmp, dst)


def download_models(
    components: tuple[str, ...] = ALL_COMPONENTS,
    assets: Assets | None = None,
    verify: bool = False,
) -> dict[str, str]:
    """Download and SHA-256 verify required mhr-mocap models.

    Returns a dict mapping each component to its resolved local path or status.
    """
    assets = assets or Assets()
    root = assets.root
    assert root is not None
    root.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}

    for comp in components:
        if comp in ("detector", "fasterrcnn_v2"):
            import torchvision.models.detection as tv_det

            log.info("Caching torchvision Faster R-CNN ResNet50-FPN v2 (BSD-3-Clause) weights...")
            tv_det.fasterrcnn_resnet50_fpn_v2(weights=tv_det.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1)
            results[comp] = "torchvision:FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1"

        elif comp in ("yolo11x", "yolo11m"):
            rel = f"yolo/{comp}.pt"
            dst = root / rel
            if not _verify_or_skip(dst, rel, verify):
                _download_url(YOLO_BASE_URL.format(f"{comp}.pt"), dst, rel)
            results[comp] = str(dst)

        elif comp == "sapiens2":
            rel = "sapiens2/sapiens2_1b_pose.safetensors"
            dst = root / rel
            if not _verify_or_skip(dst, rel, verify):
                _download_hf_file(
                    SAPIENS2_REPO,
                    "sapiens_1b_goliath_best_goliath_AP_640.safetensors",
                    SAPIENS2_REV,
                    dst,
                    rel,
                )
            results[comp] = str(dst)

        elif comp == "sam3db":
            files = (
                ("model.ckpt", "sam-3d-body-dinov3/model.ckpt"),
                ("model_config.yaml", "sam-3d-body-dinov3/model_config.yaml"),
                ("assets/mhr_model.pt", "sam-3d-body-dinov3/assets/mhr_model.pt"),
            )
            for hf_name, rel in files:
                dst = root / rel
                if not _verify_or_skip(dst, rel, verify):
                    _download_hf_file(SAM3D_REPO, hf_name, SAM3D_REV, dst, rel)
            results[comp] = str(root / "sam-3d-body-dinov3")

        elif comp == "moge2":
            from huggingface_hub import snapshot_download

            log.info("Caching MoGe-2 weights (%s) in HuggingFace cache...", MOGE2_REPO)
            local = snapshot_download(repo_id=MOGE2_REPO)
            results[comp] = str(local)

        elif comp == "sam3db_repo":
            if assets.sam3db_available():
                results[comp] = str(assets.sam3db_repo or "installed-in-site-packages")
            else:
                dst = assets.sam3db_repo or (default_cache_dir() / "third_party" / "sam-3d-body")
                dst.parent.mkdir(parents=True, exist_ok=True)
                log.info("Cloning %s -> %s", SAM3D_GIT_URL, dst)
                subprocess.run(["git", "clone", "--depth", "1", SAM3D_GIT_URL, str(dst)], check=True)
                results[comp] = str(dst)
        else:
            valid = ALL_COMPONENTS + OPTIONAL_COMPONENTS
            raise ValueError(f"Unknown model component: {comp!r}. Choose from {valid}.")

    return results
