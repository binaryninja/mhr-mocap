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

from mhr_mocap.assets import gpu_vram_gb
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


def _boxes_for_frame(
    boxes: np.ndarray | list[np.ndarray] | None,
    fi: int,
    valid_masks: list[np.ndarray] | np.ndarray | None = None,
) -> list[np.ndarray]:
    """Extract all finite active [x1, y1, x2, y2] boxes at frame `fi` (supports single or multi-person)."""
    if boxes is None:
        return []
    if isinstance(boxes, np.ndarray):
        if boxes.ndim == 1 and len(boxes) == 4:
            return [boxes] if np.isfinite(boxes).all() else []
        if boxes.ndim == 2:
            if fi < len(boxes) and np.isfinite(boxes[fi]).all():
                if valid_masks is None or bool(np.asarray(valid_masks)[fi]):
                    return [boxes[fi]]
            return []
        if boxes.ndim == 3:
            out = []
            for p in range(len(boxes)):
                if fi < boxes.shape[1] and np.isfinite(boxes[p, fi]).all():
                    if valid_masks is None or bool(valid_masks[p][fi]):
                        out.append(boxes[p, fi])
            return out
        return []
    out = []
    for p, b_seq in enumerate(boxes):
        if b_seq is None or fi >= len(b_seq):
            continue
        if valid_masks is not None and not bool(valid_masks[p][fi]):
            continue
        b = np.asarray(b_seq[fi], dtype=np.float32)
        if b.shape == (4,) and np.isfinite(b).all():
            out.append(b)
    return out


def _extract_floor_normal(
    nrm: np.ndarray,
    mask: np.ndarray,
    box: np.ndarray | list[np.ndarray] | None,
    pts: np.ndarray | None = None,
) -> tuple[np.ndarray | None, float]:
    """Extract background floor surface normal (pointing world UP, y < 0 in OpenCV cam coords).

    Accepts a single `(4,)` box or a list/`(K, 4)` array of boxes to mask out ALL people in frame.
    When MoGe-2's 3D point cloud `pts` is provided, fits a deterministic vectorized RANSAC + SVD
    3D floor plane and fuses it with the surface-normal median using pure geometric weights driven
    by the 3D floor depth baseline (`span_z`) and normal-map angular dispersion (`ang_mad`):
    - Crisp near-field indoor floors (short `span_z`, low `ang_mad`) favor the affine-invariant
      surface-normal head.
    - Wide outdoor/distant floors (large `span_z`) or noisy normal patches (high `ang_mad`) favor
      the global 3D RANSAC plane fit, cutting worst-case tilt across both indoor and outdoor scenes.
    """
    H, W = mask.shape
    m = mask.copy()
    if box is not None:
        if isinstance(box, np.ndarray) and box.ndim == 1:
            box_list = [box]
        else:
            box_list = list(box)
        for b in box_list:
            b_arr = np.asarray(b, dtype=np.float32)
            if b_arr.shape == (4,) and np.isfinite(b_arr).all():
                x1, y1, x2, y2 = b_arr
                pad_x = 0.10 * (x2 - x1)
                pad_y = 0.06 * (y2 - y1)
                m[
                    max(0, int(y1 - pad_y)) : min(H, int(y2 + pad_y)),
                    max(0, int(x1 - pad_x)) : min(W, int(x2 + pad_x)),
                ] = False

    # 1. Surface-normal median over lower-image upward-facing floor pixels
    y0 = int(0.55 * H)
    bot = nrm[y0:]
    bmsk = m[y0:]
    fl = bmsk & (bot[..., 1] < -0.78)
    if int(fl.sum()) < 300:
        fl_all = m & (nrm[..., 1] < -0.82)
        if int(fl_all.sum()) < 300:
            return None, 0.0
        pts_n = nrm[fl_all]
    else:
        pts_n = bot[fl]

    u_med = np.median(pts_n, axis=0).astype(np.float64)
    norm = float(np.linalg.norm(u_med))
    if norm < 1e-6:
        return None, 0.0
    u_med /= norm
    ang_mad = float(np.median(np.degrees(np.arccos(np.clip(pts_n @ u_med, -1.0, 1.0)))))
    cov = float(np.clip(len(pts_n) / 5000.0, 0.2, 1.0))
    tight = float(np.clip(1.0 - ang_mad / 12.0, 0.05, 1.0))
    c_med = float(cov * tight)

    if pts is None:
        return u_med.astype(np.float32), c_med

    # 2. Deterministic vectorized 3D RANSAC + Huber-SVD floor plane on MoGe-2 3D point cloud
    u_pts, c_pts, span_z = _fit_floor_plane_3d(pts, nrm, m)
    if u_pts is None or c_pts <= 0.05:
        return u_med.astype(np.float32), c_med

    # Pure geometry-adaptive fusion weight:
    # - Large 3D depth span (span_z > 3.5 m) gives long lever arm for 3D plane fitting
    # - High normal-map dispersion (ang_mad > 0.85 deg) indicates noisy local surface normals
    w_span = float(np.clip((span_z - 3.5) / 3.0, 0.0, 1.0))
    w_disp = float(np.clip((ang_mad - 0.85) / 0.50, 0.0, 1.0))
    w_pts = float(np.clip(0.15 + 0.70 * max(w_span, w_disp), 0.15, 0.85))
    u_fused = w_pts * u_pts.astype(np.float64) + (1.0 - w_pts) * u_med
    u_fused /= max(float(np.linalg.norm(u_fused)), 1e-8)
    c_fused = float(np.clip(w_pts * c_pts + (1.0 - w_pts) * c_med, 0.05, 1.0))
    return u_fused.astype(np.float32), c_fused


def _fit_floor_plane_3d(
    pts: np.ndarray,
    nrm: np.ndarray,
    masked_bg: np.ndarray,
    n_iter: int = 350,
    thresh_rel: float = 0.015,
) -> tuple[np.ndarray | None, float, float]:
    """Deterministic vectorized RANSAC + 2-iter SVD plane fit on masked 3D floor points."""
    H = masked_bg.shape[0]
    y0 = int(0.55 * H)
    fl = masked_bg[y0:] & (nrm[y0:, :, 1] < -0.82) & np.isfinite(pts[y0:]).all(axis=-1)
    if int(fl.sum()) < 300:
        fl_all = masked_bg & (nrm[..., 1] < -0.82) & np.isfinite(pts).all(axis=-1)
        if int(fl_all.sum()) < 300:
            return None, 0.0, 0.0
        pts_fl = pts[fl_all].astype(np.float64)
    else:
        pts_fl = pts[y0:][fl].astype(np.float64)

    z = pts_fl[:, 2]
    z_lo, z_hi = np.percentile(z, [5, 88])
    pts_fl = pts_fl[(z >= max(0.3, z_lo)) & (z <= z_hi)]
    if len(pts_fl) < 200:
        return None, 0.0, 0.0

    rng = np.random.default_rng(12345)
    if len(pts_fl) > 5000:
        pts_fl = pts_fl[rng.choice(len(pts_fl), 5000, replace=False)]

    z_med = float(np.median(pts_fl[:, 2]))
    thresh = max(0.020, thresh_rel * z_med)

    idx = rng.integers(0, len(pts_fl), size=(n_iter, 3))
    p0, p1, p2 = pts_fl[idx[:, 0]], pts_fl[idx[:, 1]], pts_fl[idx[:, 2]]
    ns = np.cross(p1 - p0, p2 - p0)
    nms = np.linalg.norm(ns, axis=-1, keepdims=True)
    ok = nms[:, 0] > 1e-6
    ns, p0 = ns[ok] / nms[ok], p0[ok]
    flip = ns[:, 1] > 0
    ns[flip] = -ns[flip]
    keep = ns[:, 1] < -0.78
    ns, p0 = ns[keep], p0[keep]
    if len(ns) == 0:
        return None, 0.0, 0.0

    ds = np.einsum("ij,ij->i", ns, p0)
    eval_pts = pts_fl[:1500]
    counts = (np.abs(ns @ eval_pts.T - ds[:, None]) < thresh).sum(axis=1)
    n_best = ns[int(np.argmax(counts))]
    d_best = float(np.median(pts_fl @ n_best))
    inl_mask = np.abs(pts_fl @ n_best - d_best) < thresh
    if int(inl_mask.sum()) < 100:
        return None, 0.0, 0.0

    inl = pts_fl[inl_mask]
    for _ in range(2):
        c = inl.mean(axis=0)
        _, _, vh = np.linalg.svd(inl - c, full_matrices=False)
        n_best = vh[-1]
        if n_best[1] > 0:
            n_best = -n_best
        n_best /= max(float(np.linalg.norm(n_best)), 1e-8)
        d_best = float(np.median(pts_fl @ n_best))
        inl_mask = np.abs(pts_fl @ n_best - d_best) < thresh
        if int(inl_mask.sum()) >= 100:
            inl = pts_fl[inl_mask]

    inlier_ratio = float(inl_mask.mean())
    mad = float(np.median(np.abs(inl @ n_best - d_best)))
    span_z = float(np.percentile(inl[:, 2], 90) - np.percentile(inl[:, 2], 10))
    flatness = float(np.clip(1.0 - mad / (0.6 * thresh), 0.1, 1.0))
    span_conf = float(np.clip(span_z / max(0.35 * z_med, 0.5), 0.20, 1.0))
    conf = float(np.clip(inlier_ratio * flatness * span_conf, 0.05, 1.0))
    return n_best.astype(np.float32), conf, span_z


def estimate_scene_calibration(
    frame_dir: Path | str,
    boxes: np.ndarray | list[np.ndarray] | None,
    fps: float,
    static_cam: bool = True,
    device: str = "cuda",
    model_id: str = "microsoft/moge-2-vitl-normal",
    valid_masks: list[np.ndarray] | np.ndarray | None = None,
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

    vram_gb = gpu_vram_gb(device)
    res_level = 9 if (vram_gb is None or vram_gb >= 9.0) else (7 if vram_gb >= 7.0 else 6)

    try:
        with torch.no_grad():
            for fi in kf_idxs:
                bgr = read_frame_bgr(paths[int(fi)])
                H, W = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
                out = model.infer(img_t, resolution_level=res_level)
                K_norm = out["intrinsics"].detach().cpu().numpy()
                f_px = float(0.5 * (K_norm[0, 0] * W + K_norm[1, 1] * H))
                if np.isfinite(f_px) and f_px > 50.0:
                    fs.append(f_px)
                nrm = out["normal"].detach().cpu().numpy() if out.get("normal") is not None else None
                pts = out["points"].detach().cpu().numpy() if out.get("points") is not None else None
                msk = out["mask"].detach().cpu().numpy()
                if nrm is not None:
                    box_fi = _boxes_for_frame(boxes, int(fi), valid_masks=valid_masks)
                    u, c = _extract_floor_normal(nrm, msk, box_fi, pts=pts)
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
            torch.cuda.synchronize()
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
