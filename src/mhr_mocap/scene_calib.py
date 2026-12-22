"""Automatic monocular scene camera calibration (focal length & person-masked floor normal).

Uses Microsoft's MIT-licensed MoGe-2 (`microsoft/moge-2-vitl-normal`, vendored in
`mocap/third_party/moge_pkg`) on a sparse set of keyframes (~1.2 s on GPU) to estimate:
  1. Camera focal length `f_px` / `f_mm` (35mm equivalent) when unknown.
  2. Person-masked background floor surface normal `up_cam` (world UP in OpenCV camera coords)
     plus an honest confidence score from normal angular dispersion & floor pixel coverage.
  3. Per-keyframe gravity normals for moving/handheld cameras to anchor VO pitch & roll
     against drift over arbitrarily long clips.

Gracefully degrades (returns None) if CUDA or weights are unavailable.
"""

from __future__ import annotations

import gc
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from mhr_mocap.video import frame_paths, read_frame_bgr

log = logging.getLogger("mhr_mocap.scene_calib")

_MOGE_PKG = Path(__file__).resolve().parent / "third_party" / "moge_pkg"


@dataclass
class SceneCalibration:
    f_px: float | None  # estimated focal length in pixels
    f_mm: float | None  # estimated 35mm-equivalent focal length in mm
    up_cam: np.ndarray | None  # (3,) unit vector pointing world UP in frame-0 OpenCV cam coords
    up_conf: float  # [0, 1] confidence in up_cam
    kf_idxs: np.ndarray  # (K,) int frame indices of sampled keyframes
    kf_ups: np.ndarray  # (K, 3) float32 per-keyframe world-UP normals in each keyframe's cam coords
    kf_confs: np.ndarray  # (K,) float32 per-keyframe confidences


def _extract_floor_normal(
    nrm: np.ndarray,
    mask: np.ndarray,
    box: np.ndarray | None,
) -> tuple[np.ndarray | None, float]:
    """Extract background floor surface normal (pointing world UP, y < 0 in OpenCV cam coords)."""
    H, W = mask.shape
    m = mask.copy()
    if box is not None and np.isfinite(box).all():
        x1, y1, x2, y2 = box
        pad_x = 0.08 * (x2 - x1)
        pad_y = 0.05 * (y2 - y1)
        m[
            max(0, int(y1 - pad_y)) : min(H, int(y2 + pad_y)),
            max(0, int(x1 - pad_x)) : min(W, int(x2 + pad_x)),
        ] = False

    # Sample lower 45% of image where normals point roughly upward (OpenCV Y-down -> floor normal y < -0.78)
    y0 = int(0.55 * H)
    bot = nrm[y0:]
    bmsk = m[y0:]
    fl = bmsk & (bot[..., 1] < -0.78)
    if int(fl.sum()) < 300:
        # Relax slightly to whole frame below horizon in case camera is tilted strongly
        fl_all = m & (nrm[..., 1] < -0.82)
        if int(fl_all.sum()) < 300:
            return None, 0.0
        pts_n = nrm[fl_all]
    else:
        pts_n = bot[fl]

    u = np.median(pts_n, axis=0).astype(np.float64)
    norm = float(np.linalg.norm(u))
    if norm < 1e-6:
        return None, 0.0
    u /= norm
    # Honest confidence from angular dispersion (MAD in degrees) and pixel coverage
    ang_mad = float(np.median(np.degrees(np.arccos(np.clip(pts_n @ u, -1.0, 1.0)))))
    cov = float(np.clip(len(pts_n) / 5000.0, 0.2, 1.0))
    tight = float(np.clip(1.0 - ang_mad / 12.0, 0.05, 1.0))
    return u.astype(np.float32), float(cov * tight)


def estimate_scene_calibration(
    frame_dir: Path | str,
    boxes: np.ndarray,
    fps: float,
    static_cam: bool = True,
    device: str = "cuda",
    model_id: str = "microsoft/moge-2-vitl-normal",
) -> SceneCalibration:
    """Run MoGe-2 on sparse keyframes to calibrate focal length and person-masked floor normal."""
    paths = frame_paths(frame_dir)
    T = len(paths)
    empty = SceneCalibration(
        f_px=None,
        f_mm=None,
        up_cam=None,
        up_conf=0.0,
        kf_idxs=np.zeros((0,), dtype=np.int64),
        kf_ups=np.zeros((0, 3), dtype=np.float32),
        kf_confs=np.zeros((0,), dtype=np.float32),
    )
    if T == 0:
        return empty

    if str(_MOGE_PKG) not in sys.path:
        sys.path.insert(0, str(_MOGE_PKG))

    try:
        from moge.model.v2 import MoGeModel
    except Exception as exc:
        log.warning("MoGe-2 unavailable (%s); falling back to default K / sole-only floor.", exc)
        return empty

    if static_cam:
        n_kf = min(5, T)
        kf_idxs = np.unique(np.linspace(0, T - 1, n_kf, dtype=int))
    else:
        # Moving camera: sample ~1 keyframe per second (min 5, max 25) to anchor VO tilt!
        dur = T / max(fps, 1.0)
        n_kf = int(np.clip(round(dur) + 1, min(5, T), min(25, T)))
        kf_idxs = np.unique(np.linspace(0, T - 1, n_kf, dtype=int))

    try:
        model = MoGeModel.from_pretrained(model_id).to(device).eval()
    except Exception as exc:
        log.warning("Failed to load MoGe-2 weights (%s); falling back.", exc)
        return empty

    fs: list[float] = []
    kf_ups: list[np.ndarray] = []
    kf_confs: list[float] = []
    W = H = 0

    try:
        with torch.no_grad():
            for fi in kf_idxs:
                bgr = read_frame_bgr(paths[int(fi)])
                H, W = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
                out = model.infer(img_t)
                K_norm = out["intrinsics"].detach().cpu().numpy()
                f_px = float(0.5 * (K_norm[0, 0] * W + K_norm[1, 1] * H))
                if np.isfinite(f_px) and f_px > 50.0:
                    fs.append(f_px)
                nrm = out["normal"].detach().cpu().numpy() if out.get("normal") is not None else None
                msk = out["mask"].detach().cpu().numpy()
                if nrm is not None:
                    box_fi = boxes[int(fi)] if boxes is not None and int(fi) < len(boxes) else None
                    u, c = _extract_floor_normal(nrm, msk, box_fi)
                else:
                    u, c = None, 0.0
                if u is None:
                    kf_ups.append(np.array([0.0, -1.0, 0.0], dtype=np.float32))
                    kf_confs.append(0.0)
                else:
                    kf_ups.append(u)
                    kf_confs.append(c)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    f_med = float(np.median(fs)) if fs else None
    f_mm = None
    if f_med is not None and W > 0 and H > 0:
        # Clamp to realistic lens range [16 mm, 120 mm] to guard against extreme degenerate frames
        f_mm_raw = f_med * float(math.hypot(36.0, 24.0)) / float(math.hypot(W, H))
        f_mm = float(np.clip(f_mm_raw, 16.0, 120.0))
        f_med = f_mm * float(math.hypot(W, H)) / float(math.hypot(36.0, 24.0))

    ups_arr = np.stack(kf_ups, axis=0).astype(np.float32) if kf_ups else np.zeros((0, 3), dtype=np.float32)
    confs_arr = np.asarray(kf_confs, dtype=np.float32)

    valid = confs_arr > 0.25
    if static_cam and valid.any():
        # Weighted average across static keyframes
        w = confs_arr[valid][:, None]
        u_med = (ups_arr[valid] * w).sum(axis=0)
        u_med = (u_med / max(float(np.linalg.norm(u_med)), 1e-8)).astype(np.float32)
        c_med = float(np.median(confs_arr[valid]))
    elif not static_cam and valid.any():
        # For moving camera, use earliest confident keyframe (closest to frame 0) as frame-0 reference
        first_v = int(np.flatnonzero(valid)[0])
        u_med = ups_arr[first_v]
        c_med = float(confs_arr[first_v])
    else:
        u_med = None
        c_med = 0.0

    return SceneCalibration(
        f_px=f_med,
        f_mm=f_mm,
        up_cam=u_med,
        up_conf=c_med,
        kf_idxs=kf_idxs.astype(np.int64),
        kf_ups=ups_arr,
        kf_confs=confs_arr,
    )
