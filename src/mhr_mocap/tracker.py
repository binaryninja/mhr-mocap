"""Permissive multi-person detection and pure-Python Kalman ByteTrack tracking.

Default detector:
- `fasterrcnn_v2` / `fasterrcnn_v2_fast`: torchvision Faster R-CNN ResNet50-FPN v2 (BSD-3-Clause,
  pure PyTorch CUDA BF16, zero AGPL dependencies, high overlapping-person recall).
- `fcos`: torchvision FCOS ResNet50-FPN (BSD-3-Clause).
- Optional `rtdetrv2_r50` / `rtdetrv2_r101`: HuggingFace RT-DETRv2 (Apache-2.0, requires `transformers`).
- Optional legacy `yolo11x` / `yolo11m`: Ultralytics YOLO11 (AGPL-3.0, only if explicitly requested
  and `ultralytics` is installed).

Tracking:
- Pure-Python multi-person ByteTrack with constant-velocity Kalman filtering, 2-stage high/low
  confidence Hungarian association (`scipy.optimize.linear_sum_assignment`), and velocity +
  appearance-assisted cross-occlusion tracklet stitching.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import linear_sum_assignment

from mhr_mocap.assets import gpu_vram_gb, has_native_bf16
from mhr_mocap.video import frame_paths, read_frame_bgr

log = logging.getLogger("mhr_mocap.tracker")

PERMISSIVE_DETECTORS = (
    "fasterrcnn_v2",
    "fasterrcnn_v2_fast",
    "fcos",
    "rtdetrv2_r50",
    "rtdetrv2_r101",
)
LEGACY_YOLO_DETECTORS = ("yolo11x", "yolo11m")
ALL_DETECTORS = PERMISSIVE_DETECTORS + LEGACY_YOLO_DETECTORS


@dataclass
class PersonTrack:
    """Temporally smoothed bounding-box track for one person across a T-frame video."""

    track_id: int
    boxes: np.ndarray  # (T, 4) float32 [x1, y1, x2, y2], finite on all frames (nearest-held outside valid)
    valid: np.ndarray  # (T,) bool — True where person is present (including short bridged occlusion gaps)
    observed: np.ndarray  # (T,) bool — True only where detector directly matched this person
    scores: np.ndarray  # (T,) float32 — detector confidence (0.0 on unobserved frames)
    prominence: float  # area * center-weight sum across observed frames (higher = more prominent)

    @property
    def num_valid(self) -> int:
        return int(self.valid.sum())

    @property
    def num_observed(self) -> int:
        return int(self.observed.sum())

    @property
    def frame_span(self) -> tuple[int, int]:
        idx = np.flatnonzero(self.valid)
        if len(idx) == 0:
            return (0, 0)
        return (int(idx[0]), int(idx[-1]))


@contextmanager
def _preserve_cublas_workspace():
    """Prevent Ultralytics from mutating `CUBLAS_WORKSPACE_CONFIG` mid-process.

    Ultralytics sets `CUBLAS_WORKSPACE_CONFIG=":4096:8"` on import/init; mutating this env var
    after cuBLAS handles are already active in a multi-video process causes `CUBLAS_STATUS_INTERNAL_ERROR`
    or silently corrupted GEMM outputs in downstream PyTorch / TorchScript models on CUDA 12.8.
    """
    prev = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = prev


def _interpolate_missing(boxes: np.ndarray, present: np.ndarray) -> np.ndarray:
    out = boxes.copy()
    idx = np.arange(len(boxes))
    good = np.flatnonzero(present)
    if len(good) == 0:
        raise RuntimeError("No valid detections in track")
    for c in range(4):
        out[:, c] = np.interp(idx, good, boxes[good, c])
    return out


def smooth_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Remove 1-frame detector spikes and smoothly filter bounding boxes."""
    out = boxes.astype(np.float32).copy()
    if len(out) >= 5:
        out = median_filter(out, size=(3, 1), mode="nearest")
    if len(out) >= 7:
        out = gaussian_filter1d(out, sigma=1.2, axis=0, mode="nearest")
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(width - 1))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(height - 1))
    out[:, 2] = np.maximum(out[:, 2], out[:, 0] + 4.0)
    out[:, 3] = np.maximum(out[:, 3], out[:, 1] + 4.0)
    return out


def _smooth_boxes_masked(boxes: np.ndarray, valid: np.ndarray, width: int, height: int) -> np.ndarray:
    """Smooth each contiguous valid segment independently without smearing across absent gaps."""
    out = boxes.astype(np.float32).copy()
    T = len(out)
    i = 0
    while i < T:
        if valid[i]:
            j = i + 1
            while j < T and valid[j]:
                j += 1
            out[i:j] = smooth_boxes(out[i:j], width, height)
            i = j
        else:
            i += 1
    # Nearest-hold outside valid segments so every frame holds a finite, valid box
    if valid.any() and not valid.all():
        good = np.flatnonzero(valid)
        for fi in np.flatnonzero(~valid):
            nearest = good[int(np.argmin(np.abs(good - fi)))]
            out[fi] = out[nearest]
    return out


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix (M, N) between two arrays of [x1, y1, x2, y2] boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a = boxes_a[:, None, :]  # (M, 1, 4)
    b = boxes_b[None, :, :]  # (1, N, 4)
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = np.maximum(area_a + area_b - inter, 1e-6)
    return (inter / union).astype(np.float32)


def _box_ioa_matrix(boxes_small: np.ndarray, boxes_large: np.ndarray) -> np.ndarray:
    """Compute intersection over area of `boxes_small` (M, N) — catches nested torso/limb sub-boxes."""
    if len(boxes_small) == 0 or len(boxes_large) == 0:
        return np.zeros((len(boxes_small), len(boxes_large)), dtype=np.float32)
    a = boxes_small[:, None, :]
    b = boxes_large[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(1e-6, (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]))
    return (inter / area_a).astype(np.float32)


def _union_coverage_frac(box: np.ndarray, kept_boxes: np.ndarray, grid: int = 24) -> float:
    """Exact-enough fraction of `box` covered by the union of `kept_boxes` (catches merged-pair boxes)."""
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if x2 <= x1 + 1.0 or y2 <= y1 + 1.0 or len(kept_boxes) == 0:
        return 0.0
    xs = np.linspace(x1 + 0.5 * (x2 - x1) / grid, x2 - 0.5 * (x2 - x1) / grid, grid)
    ys = np.linspace(y1 + 0.5 * (y2 - y1) / grid, y2 - 0.5 * (y2 - y1) / grid, grid)
    gx, gy = np.meshgrid(xs, ys)
    cov = np.zeros((grid, grid), dtype=bool)
    for kb in kept_boxes:
        cov |= (gx >= kb[0]) & (gx <= kb[2]) & (gy >= kb[1]) & (gy <= kb[3])
    return float(cov.mean())


def _nms_boxes(dets: np.ndarray, iou_thresh: float = 0.55) -> np.ndarray:
    """Person-aware NMS suppressing standard duplicates, nested torso/limb sub-boxes, and merged-pair boxes."""
    if len(dets) <= 1:
        return dets
    order = np.argsort(-dets[:, 4])
    kept: list[int] = []

    for idx_val in order.tolist():
        cand = dets[idx_val]
        c_box = cand[:4]
        c_score = float(cand[4])
        c_area = max(1e-6, float((c_box[2] - c_box[0]) * (c_box[3] - c_box[1])))
        suppress = False

        if kept:
            k_arr = dets[kept]
            k_boxes = k_arr[:, :4]
            k_scores = k_arr[:, 4]
            ious = _box_iou_matrix(c_box[None], k_boxes)[0]
            if float(ious.max()) >= iou_thresh:
                suppress = True

            if not suppress:
                ioas = _box_ioa_matrix(c_box[None], k_boxes)[0]  # fraction of cand inside each kept box
                for ki in range(len(kept)):
                    kb = k_boxes[ki]
                    ks = float(k_scores[ki])
                    kh = max(1.0, float(kb[3] - kb[1]))
                    k_area = max(1e-6, float((kb[2] - kb[0]) * kh))
                    ioa = float(ioas[ki])
                    if ioa >= 0.85:
                        # 1. Upper-body / torso sub-box sharing top-of-head edge with higher-conf full-body box
                        same_head = abs(float(c_box[1] - kb[1])) <= 0.16 * kh
                        if same_head and c_score < max(0.90, ks - 0.05):
                            suppress = True
                            break
                        # 2. Tiny body-part sub-box (shoe, hand, head) nested inside full person
                        if c_area <= 0.16 * k_area and ioa >= 0.88:
                            suppress = True
                            break
                        # 3. Weak nested fragment wholly inside a very confident person box
                        if ks >= 0.92 and c_score < 0.85 and ioa >= 0.90:
                            suppress = True
                            break

            # 4. Merged-pair duplicate box spanning 2+ already-kept confident people
            if not suppress and len(kept) >= 2 and c_score < 0.88:
                ioas_in_cand = _box_ioa_matrix(k_boxes, c_box[None])[:, 0]
                ioas_cand_in_k = _box_ioa_matrix(c_box[None], k_boxes)[0]
                n_overlap = int(((ioas_in_cand >= 0.45) | (ioas_cand_in_k >= 0.25)).sum())
                if n_overlap >= 2 and _union_coverage_frac(c_box, k_boxes) >= 0.82:
                    suppress = True

        if not suppress:
            kept.append(idx_val)

    return dets[kept]


def _deduplicate_tracks(candidates: list[tuple[PersonTrack, float]]) -> list[tuple[PersonTrack, float]]:
    """Drop lower-prominence shadow tracks that heavily overlap a stronger kept track on co-visible frames."""
    kept: list[tuple[PersonTrack, float]] = []
    for cand, h_frac in candidates:
        is_dup = False
        for ref, _ in kept:
            co = ref.valid & cand.valid
            n_co = int(co.sum())
            if n_co == 0 or n_co < 0.50 * max(1, cand.num_valid):
                continue
            b_ref = ref.boxes[co]
            b_cand = cand.boxes[co]
            ix1 = np.maximum(b_ref[:, 0], b_cand[:, 0])
            iy1 = np.maximum(b_ref[:, 1], b_cand[:, 1])
            ix2 = np.minimum(b_ref[:, 2], b_cand[:, 2])
            iy2 = np.minimum(b_ref[:, 3], b_cand[:, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            a_ref = np.maximum(1e-6, (b_ref[:, 2] - b_ref[:, 0]) * (b_ref[:, 3] - b_ref[:, 1]))
            a_cand = np.maximum(1e-6, (b_cand[:, 2] - b_cand[:, 0]) * (b_cand[:, 3] - b_cand[:, 1]))
            med_iou = float(np.median(inter / np.maximum(1e-6, a_ref + a_cand - inter)))
            med_ioa = float(np.median(inter / a_cand))
            med_h_ref = float(np.median(b_ref[:, 3] - b_ref[:, 1]))
            med_top_diff = float(np.median(np.abs(b_cand[:, 1] - b_ref[:, 1])))
            if med_iou >= 0.45 or (med_ioa >= 0.85 and med_top_diff <= 0.18 * max(1.0, med_h_ref)):
                is_dup = True
                break
        if not is_dup:
            kept.append((cand, h_frac))
    return kept


def _xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    w = max(float(box[2] - box[0]), 2.0)
    h = max(float(box[3] - box[1]), 2.0)
    return np.array([box[0] + 0.5 * w, box[1] + 0.5 * h, w / h, h], dtype=np.float64)


def _xyah_to_xyxy(xyah: np.ndarray) -> np.ndarray:
    cx, cy, a, h = float(xyah[0]), float(xyah[1]), max(float(xyah[2]), 0.1), max(float(xyah[3]), 4.0)
    w = a * h
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)


class _KalmanBoxTrack:
    """Constant-velocity 8-DOF Kalman tracker for a single bounding box `[cx, cy, a, h, vx, vy, va, vh]`."""

    _F = np.eye(8, dtype=np.float64)
    for _i in range(4):
        _F[_i, _i + 4] = 1.0
    _H = np.eye(4, 8, dtype=np.float64)

    def __init__(self, track_id: int, box: np.ndarray, score: float, frame_idx: int) -> None:
        self.track_id = track_id
        xyah = _xyxy_to_xyah(box)
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = xyah
        h = max(xyah[3], 10.0)
        std = np.array(
            [2.0 * 0.05 * h, 2.0 * 0.05 * h, 1e-2, 2.0 * 0.05 * h, 10.0 * 0.00625 * h, 10.0 * 0.00625 * h, 1e-5, 10.0 * 0.00625 * h],
            dtype=np.float64,
        )
        self.cov = np.diag(std**2)
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.last_frame = frame_idx
        self.last_score = float(score)
        self.frames: list[int] = [frame_idx]
        self.boxes: list[np.ndarray] = [box.astype(np.float32).copy()]
        self.scores: list[float] = [float(score)]

    def predict(self) -> np.ndarray:
        self.age += 1
        self.time_since_update += 1
        # Damp velocity gently while lost so boxes don't fly off screen during long occlusions
        if self.time_since_update > 1:
            self.mean[4:] *= 0.85
        if self.mean[3] + self.mean[7] <= 4.0:
            self.mean[7] = 0.0
        h = max(float(self.mean[3]), 10.0)
        q_std = np.array(
            [0.05 * h, 0.05 * h, 1e-2, 0.05 * h, 0.00625 * h, 0.00625 * h, 1e-5, 0.00625 * h],
            dtype=np.float64,
        )
        self.mean = self._F @ self.mean
        self.cov = self._F @ self.cov @ self._F.T + np.diag(q_std**2)
        return self.predicted_xyxy()

    def predicted_xyxy(self) -> np.ndarray:
        return _xyah_to_xyxy(self.mean[:4])

    def update(self, box: np.ndarray, score: float, frame_idx: int) -> None:
        z = _xyxy_to_xyah(box)
        h = max(float(self.mean[3]), 10.0)
        r_std = np.array([0.05 * h, 0.05 * h, 1e-1, 0.05 * h], dtype=np.float64)
        R = np.diag(r_std**2)
        S = self._H @ self.cov @ self._H.T + R
        K = self.cov @ self._H.T @ np.linalg.inv(S)
        self.mean = self.mean + K @ (z - self._H @ self.mean)
        self.cov = (np.eye(8) - K @ self._H) @ self.cov
        self.hits += 1
        self.time_since_update = 0
        self.last_frame = frame_idx
        self.last_score = float(score)
        self.frames.append(frame_idx)
        self.boxes.append(box.astype(np.float32).copy())
        self.scores.append(float(score))


def _hungarian_iou_match(
    tracks: list[_KalmanBoxTrack],
    dets: np.ndarray,
    iou_thresh: float,
    use_center_fallback: bool = False,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimal 1-to-1 Hungarian assignment on IoU (plus optional normalized center-distance gate)."""
    if not tracks or len(dets) == 0:
        return [], list(range(len(tracks))), list(range(len(dets)))

    t_boxes = np.stack([tr.predicted_xyxy() for tr in tracks], axis=0)
    ious = _box_iou_matrix(t_boxes, dets[:, :4])

    # Build cost matrix: 1 - IoU; optionally allow small-IoU recovery when centers are very close
    cost = 1.0 - ious.astype(np.float64)
    allowed = ious >= iou_thresh
    if use_center_fallback:
        tc = 0.5 * (t_boxes[:, :2] + t_boxes[:, 2:])
        dc = 0.5 * (dets[:, :2] + dets[:, 2:4])
        th = np.maximum(t_boxes[:, 3] - t_boxes[:, 1], 16.0)
        dh = np.maximum(dets[:, 3] - dets[:, 1], 16.0)
        h_avg = 0.5 * (th[:, None] + dh[None, :])
        h_ratio = np.minimum(th[:, None], dh[None, :]) / np.maximum(th[:, None], dh[None, :])
        cdist = np.linalg.norm(tc[:, None, :] - dc[None, :, :], axis=-1) / h_avg
        near = (cdist < 0.55) & (h_ratio > 0.60)
        allowed = allowed | near
        cost = np.where(ious >= iou_thresh, cost, np.where(near, 0.80 + 0.35 * cdist, 1e4))
    else:
        cost = np.where(allowed, cost, 1e4)

    rows, cols = linear_sum_assignment(cost)
    matches: list[tuple[int, int]] = []
    unmatched_t = set(range(len(tracks)))
    unmatched_d = set(range(len(dets)))
    for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
        if allowed[r, c]:
            matches.append((r, c))
            unmatched_t.discard(r)
            unmatched_d.discard(c)
    return matches, sorted(unmatched_t), sorted(unmatched_d)


def _torso_hsv_hist(bgr: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Extract normalized 2D Hue-Saturation histogram from the upper-torso sub-box (clothing cue)."""
    H, W = bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 12 or bh < 24:
        return None
    # Central torso region [x: 25%..75%, y: 18%..58%] avoids background & limbs
    tx1 = max(0, int(round(x1 + 0.25 * bw)))
    tx2 = min(W, int(round(x1 + 0.75 * bw)))
    ty1 = max(0, int(round(y1 + 0.18 * bh)))
    ty2 = min(H, int(round(y1 + 0.58 * bh)))
    if tx2 - tx1 < 6 or ty2 - ty1 < 8:
        return None
    crop = bgr[ty1:ty2, tx1:tx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel().astype(np.float32)
    s = float(hist.sum())
    if s < 1e-6:
        return None
    return hist / s


def _stitch_tracklets(
    raw_tracks: list[_KalmanBoxTrack],
    width: int,
    height: int,
    max_gap: int = 30,
    paths: list[Path] | None = None,
) -> list[_KalmanBoxTrack]:
    """Re-link fragmented tracklets split by brief full occlusions (crossing dancers)."""
    if len(raw_tracks) <= 1 or max_gap <= 0:
        return raw_tracks

    # Sort by first observed frame
    tracks = sorted(raw_tracks, key=lambda tr: tr.frames[0])

    # Optional lazy HSV torso appearance cache for boundary frames
    hist_cache: dict[tuple[int, str], np.ndarray | None] = {}
    img_cache: dict[int, np.ndarray] = {}

    def _get_hist(tr_idx: int, end: str) -> np.ndarray | None:
        if paths is None:
            return None
        key = (tr_idx, end)
        if key in hist_cache:
            return hist_cache[key]
        tr = tracks[tr_idx]
        idxs = list(range(max(0, len(tr.frames) - 3), len(tr.frames))) if end == "end" else list(range(min(3, len(tr.frames))))
        hists = []
        for k in idxs:
            fi = tr.frames[k]
            if fi not in img_cache:
                if len(img_cache) > 128:
                    img_cache.clear()
                img_cache[fi] = read_frame_bgr(paths[fi])
            h = _torso_hsv_hist(img_cache[fi], tr.boxes[k])
            if h is not None:
                hists.append(h)
        res = np.mean(hists, axis=0) if hists else None
        hist_cache[key] = res
        return res

    # Iteratively merge the best compatible non-overlapping pair (A ends before B starts)
    merged = True
    while merged and len(tracks) > 1:
        merged = False
        best_cost = 1e9
        best_pair: tuple[int, int] | None = None
        for i in range(len(tracks)):
            a = tracks[i]
            f_end = a.frames[-1]
            b_end = a.boxes[-1]
            c_end = 0.5 * (b_end[:2] + b_end[2:])
            h_end = max(float(b_end[3] - b_end[1]), 16.0)
            # Estimate trailing velocity from last <= 5 frames of track A (clamped)
            if len(a.frames) >= 2:
                k0 = max(0, len(a.frames) - 5)
                dt = max(1, a.frames[-1] - a.frames[k0])
                c0 = 0.5 * (a.boxes[k0][:2] + a.boxes[k0][2:])
                vel = (c_end - c0) / float(dt)
                max_v = 0.12 * h_end
                vnorm = float(np.linalg.norm(vel))
                if vnorm > max_v:
                    vel = vel * (max_v / vnorm)
            else:
                vel = np.zeros(2, dtype=np.float32)

            for j in range(len(tracks)):
                if i == j:
                    continue
                b = tracks[j]
                gap = b.frames[0] - f_end
                if gap <= 0 or gap > max_gap:
                    continue
                b_start = b.boxes[0]
                c_start = 0.5 * (b_start[:2] + b_start[2:])
                h_start = max(float(b_start[3] - b_start[1]), 16.0)
                h_ratio = min(h_end, h_start) / max(h_end, h_start)
                if h_ratio < 0.65:
                    continue
                h_avg = 0.5 * (h_end + h_start)
                # Predict position using damped constant velocity (damping reflects turns/stops)
                eff_dt = min(float(gap), 12.0)
                c_pred = c_end + vel * (0.65 * eff_dt)
                dist_pred = float(np.linalg.norm(c_start - c_pred)) / h_avg
                dist_stat = float(np.linalg.norm(c_start - c_end)) / h_avg
                dist_norm = min(dist_pred, dist_stat)
                max_dist = 0.45 + 0.055 * gap
                if dist_norm > max_dist:
                    continue

                # Optional appearance cosine distance on upper-torso HSV histograms
                app_cost = 0.0
                if paths is not None:
                    ha = _get_hist(i, "end")
                    hb = _get_hist(j, "start")
                    if ha is not None and hb is not None:
                        bc = float(np.sum(np.sqrt(np.maximum(ha * hb, 0.0))))  # Bhattacharyya coeff in [0, 1]
                        if bc < 0.52:
                            continue
                        app_cost = 1.2 * (1.0 - bc)

                cost = dist_norm + 0.015 * gap + 0.4 * (1.0 - h_ratio) + app_cost
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j)

        if best_pair is not None:
            i, j = best_pair
            a, b = tracks[i], tracks[j]
            a.frames.extend(b.frames)
            a.boxes.extend(b.boxes)
            a.scores.extend(b.scores)
            a.hits += b.hits
            a.last_frame = b.last_frame
            a.last_score = b.last_score
            tracks.pop(j)
            hist_cache.clear()
            merged = True

    return tracks


def run_bytetrack(
    detections_per_frame: list[np.ndarray],
    width: int,
    height: int,
    high_thresh: float = 0.50,
    low_thresh: float = 0.15,
    new_track_thresh: float = 0.58,
    match_thresh: float = 0.25,
    track_buffer: int = 30,
    max_interp_gap: int = 18,
    min_track_frames: int = 10,
    min_box_height_frac: float = 0.12,
    max_people: int = 0,
    frame_paths_for_reid: list[Path] | None = None,
) -> list[PersonTrack]:
    """Run pure-Python 2-stage Kalman ByteTrack on per-frame person detections.

    Args:
        detections_per_frame: length-T list of `(K_t, 5)` float32 arrays `[x1, y1, x2, y2, score]`.
        width, height: video frame dimensions in pixels.
        max_people: `0` = keep all valid people; `N >= 1` = keep top N by prominence.
            When `max_people == 1`, guarantees full `[0..T)` interpolation for single-person parity.
        min_track_frames: minimum observed/valid frames to keep a secondary track (clamped for short clips).
        min_box_height_frac: minimum median box height as a fraction of image height to filter tiny bystanders.
    Returns:
        List of `PersonTrack` sorted by descending prominence (`person_00` is the primary subject).
    """
    T = len(detections_per_frame)
    if T == 0:
        return []

    active: list[_KalmanBoxTrack] = []
    lost: list[_KalmanBoxTrack] = []
    finished: list[_KalmanBoxTrack] = []
    next_id = 1

    for fi in range(T):
        raw = detections_per_frame[fi]
        if raw is None or len(raw) == 0:
            dets = np.zeros((0, 5), dtype=np.float32)
        else:
            dets = np.asarray(raw, dtype=np.float32).reshape(-1, 5)
            # Filter degenerate boxes and apply person-aware NMS (eliminates nested torso/shoe/merged duplicates)
            keep_sz = (dets[:, 2] - dets[:, 0] >= 8.0) & (dets[:, 3] - dets[:, 1] >= 16.0) & (dets[:, 4] >= low_thresh)
            dets = _nms_boxes(dets[keep_sz], iou_thresh=0.55)

        high_mask = dets[:, 4] >= high_thresh if len(dets) > 0 else np.zeros((0,), dtype=bool)
        high_dets = dets[high_mask]
        low_dets = dets[~high_mask]

        # Predict all active & lost tracks forward by 1 frame
        for tr in active:
            tr.predict()
        for tr in lost:
            tr.predict()

        # Stage 1: Match active tracks to high-confidence detections
        m1, unm_active, unm_high = _hungarian_iou_match(active, high_dets, iou_thresh=match_thresh)
        next_active: list[_KalmanBoxTrack] = []
        for ti, di in m1:
            tr = active[ti]
            tr.update(high_dets[di, :4], float(high_dets[di, 4]), fi)
            next_active.append(tr)

        # Stage 2: Match remaining active tracks to low-confidence detections (ByteTrack occlusion hold!)
        rem_active = [active[i] for i in unm_active]
        m2, unm_active2, _ = _hungarian_iou_match(rem_active, low_dets, iou_thresh=0.30)
        for ti, di in m2:
            tr = rem_active[ti]
            tr.update(low_dets[di, :4], float(low_dets[di, 4]), fi)
            next_active.append(tr)

        # Unmatched active tracks move to lost pool
        newly_lost = [rem_active[i] for i in unm_active2]

        # Stage 3: Re-activate lost tracks using remaining high-confidence detections
        rem_high_dets = high_dets[unm_high] if len(unm_high) > 0 else np.zeros((0, 5), dtype=np.float32)
        m3, unm_lost, unm_high2 = _hungarian_iou_match(
            lost, rem_high_dets, iou_thresh=match_thresh, use_center_fallback=True
        )
        for ti, di in m3:
            tr = lost[ti]
            tr.update(rem_high_dets[di, :4], float(rem_high_dets[di, 4]), fi)
            next_active.append(tr)

        next_lost: list[_KalmanBoxTrack] = []
        for li in unm_lost:
            tr = lost[li]
            if tr.time_since_update <= track_buffer:
                next_lost.append(tr)
            else:
                finished.append(tr)
        next_lost.extend(newly_lost)

        # Spawn new tracks from remaining confident unmatched detections
        for di in unm_high2:
            d = rem_high_dets[di]
            if float(d[4]) >= new_track_thresh or (fi == 0 and float(d[4]) >= high_thresh):
                tr = _KalmanBoxTrack(next_id, d[:4], float(d[4]), fi)
                next_id += 1
                next_active.append(tr)

        active = next_active
        lost = next_lost

    all_raw = finished + active + lost
    # Drop 1-frame noise flashes unless video itself is tiny
    min_hits = 1 if T <= 3 else 2
    all_raw = [tr for tr in all_raw if len(tr.frames) >= min_hits]

    if not all_raw:
        # Fallback: take highest-score detection per frame across the whole video (single track)
        obs = np.zeros(T, dtype=bool)
        boxes = np.zeros((T, 4), dtype=np.float32)
        scores = np.zeros(T, dtype=np.float32)
        for fi, raw in enumerate(detections_per_frame):
            if raw is not None and len(raw) > 0:
                arr = np.asarray(raw, dtype=np.float32).reshape(-1, 5)
                best = int(np.argmax(arr[:, 4]))
                obs[fi] = True
                boxes[fi] = arr[best, :4]
                scores[fi] = float(arr[best, 4])
        if not obs.any():
            return []
        boxes = smooth_boxes(_interpolate_missing(boxes, obs), width, height)
        valid = np.ones(T, dtype=bool)
        area = ((boxes[obs, 2] - boxes[obs, 0]) * (boxes[obs, 3] - boxes[obs, 1])) / float(width * height)
        return [PersonTrack(track_id=1, boxes=boxes, valid=valid, observed=obs, scores=scores, prominence=float(area.sum()))]

    # Post-pass: stitch fragmented tracklets split across full occlusions
    stitched = _stitch_tracklets(
        all_raw, width=width, height=height, max_gap=max(track_buffer, max_interp_gap), paths=frame_paths_for_reid
    )

    # Convert each tracklet into a PersonTrack with prominence score and short-gap bridging
    candidates: list[tuple[PersonTrack, float]] = []
    for tr in stitched:
        obs = np.zeros(T, dtype=bool)
        boxes = np.zeros((T, 4), dtype=np.float32)
        scores = np.zeros(T, dtype=np.float32)
        for fi, box, sc in zip(tr.frames, tr.boxes, tr.scores, strict=True):
            obs[fi] = True
            boxes[fi] = box
            scores[fi] = sc

        obs_idx = np.flatnonzero(obs)
        if len(obs_idx) == 0:
            continue

        # Bridge short interior gaps (<= max_interp_gap) linearly; leave long absences invalid
        valid = obs.copy()
        for k in range(len(obs_idx) - 1):
            a_i, b_i = int(obs_idx[k]), int(obs_idx[k + 1])
            gap = b_i - a_i - 1
            if 0 < gap <= max_interp_gap:
                valid[a_i + 1 : b_i] = True
                for c in range(4):
                    boxes[a_i + 1 : b_i, c] = np.linspace(boxes[a_i, c], boxes[b_i, c], gap + 2)[1:-1]

        # Prominence: sum of center-weighted relative area over observed frames
        b_obs = boxes[obs]
        rel_area = ((b_obs[:, 2] - b_obs[:, 0]) * (b_obs[:, 3] - b_obs[:, 1])) / float(max(1, width * height))
        cx = 0.5 * (b_obs[:, 0] + b_obs[:, 2]) / float(max(1, width))
        cy = 0.5 * (b_obs[:, 1] + b_obs[:, 3]) / float(max(1, height))
        center_w = 1.0 - 0.3 * np.hypot(cx - 0.5, cy - 0.5)
        prom = float((rel_area * center_w).sum())
        med_h_frac = float(np.median(b_obs[:, 3] - b_obs[:, 1]) / float(max(1, height)))

        boxes_sm = _smooth_boxes_masked(boxes, valid, width, height)
        pt = PersonTrack(
            track_id=tr.track_id,
            boxes=boxes_sm,
            valid=valid,
            observed=obs,
            scores=scores,
            prominence=prom,
        )
        candidates.append((pt, med_h_frac))

    # Sort descending by prominence (person_00 = primary foreground subject) and deduplicate shadow tracks
    candidates.sort(key=lambda item: item[0].prominence, reverse=True)
    candidates = _deduplicate_tracks(candidates)
    if not candidates:
        return []

    eff_min_frames = min(min_track_frames, max(1, T // 2))
    kept = [
        pt
        for pt, h_frac in candidates
        if pt.num_valid >= eff_min_frames and h_frac >= min_box_height_frac
    ]
    # Safety fallback: ALWAYS retain the primary subject even in very distant wide-angle shots!
    if not kept:
        kept = [candidates[0][0]]

    if max_people > 0:
        kept = kept[:max_people]

    # Single-person parity mode: interpolate across all T frames cleanly (matching v1.2.0)
    if max_people == 1:
        p0 = kept[0]
        if not p0.valid.all():
            boxes_full = _interpolate_missing(p0.boxes, p0.observed if p0.observed.any() else p0.valid)
            boxes_full = smooth_boxes(boxes_full, width, height)
            kept[0] = PersonTrack(
                track_id=p0.track_id,
                boxes=boxes_full,
                valid=np.ones(T, dtype=bool),
                observed=p0.observed,
                scores=p0.scores,
                prominence=p0.prominence,
            )

    # Re-index track IDs cleanly 0..N-1 in prominence order
    out: list[PersonTrack] = []
    for new_id, tr in enumerate(kept):
        out.append(
            PersonTrack(
                track_id=new_id,
                boxes=tr.boxes,
                valid=tr.valid,
                observed=tr.observed,
                scores=tr.scores,
                prominence=tr.prominence,
            )
        )
    return out


class PersonTracker:
    """Multi-person detector + pure-Python Kalman ByteTrack tracker.

    Defaults to `fasterrcnn_v2` (torchvision BSD-3-Clause, pure PyTorch CUDA BF16, zero AGPL).
    Also supports `fasterrcnn_v2_fast`, `fcos`, optional Apache-2.0 `rtdetrv2_r50` / `rtdetrv2_r101`,
    and optional legacy `yolo11x` / `yolo11m` if explicitly requested and `ultralytics` is installed.
    """

    def __init__(
        self,
        detector: Path | str = "fasterrcnn_v2",
        device: str = "cuda",
        conf: float = 0.35,
        batch_size: int | None = None,
    ) -> None:
        self.device = device
        self.conf = float(conf)
        if batch_size is None:
            vram_gb = gpu_vram_gb(device)
            if vram_gb is None or vram_gb >= 12.0:
                self.batch_size = 8
            elif vram_gb >= 7.5:
                self.batch_size = 4
            else:
                self.batch_size = 2
        else:
            self.batch_size = int(batch_size)
        self.low_conf = min(0.15, max(0.05, self.conf * 0.45))

        det_str = str(detector)
        is_yolo_path = isinstance(detector, Path) or det_str.endswith(".pt") or det_str in LEGACY_YOLO_DETECTORS
        if is_yolo_path:
            self.backend = "yolo"
            self.detector_name = Path(det_str).stem
            with _preserve_cublas_workspace():
                from ultralytics import YOLO

                self.model = YOLO(det_str)
            self.processor = None
        elif det_str in ("fasterrcnn_v2", "fasterrcnn_v2_fast", "fcos"):
            import torchvision.models.detection as tv_det

            self.backend = "torchvision"
            self.detector_name = det_str
            if det_str == "fasterrcnn_v2":
                self.model = tv_det.fasterrcnn_resnet50_fpn_v2(
                    weights=tv_det.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                    box_score_thresh=self.low_conf,
                    box_nms_thresh=0.60,
                )
            elif det_str == "fasterrcnn_v2_fast":
                self.model = tv_det.fasterrcnn_resnet50_fpn_v2(
                    weights=tv_det.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                    min_size=576,
                    max_size=960,
                    box_score_thresh=self.low_conf,
                    box_nms_thresh=0.60,
                )
            else:
                self.model = tv_det.fcos_resnet50_fpn(
                    weights=tv_det.FCOS_ResNet50_FPN_Weights.COCO_V1,
                    score_thresh=self.low_conf,
                    nms_thresh=0.60,
                )
            self.model.to(device).eval()
            self.processor = None
        elif det_str in ("rtdetrv2_r50", "rtdetrv2_r101"):
            from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

            self.backend = "rtdetrv2"
            self.detector_name = det_str
            repo = "PekingU/rtdetr_v2_r50vd" if det_str == "rtdetrv2_r50" else "PekingU/rtdetr_v2_r101vd"
            self.processor = AutoImageProcessor.from_pretrained(repo)
            self.model = RTDetrV2ForObjectDetection.from_pretrained(repo).to(device).eval()
        else:
            raise ValueError(f"Unknown detector {detector!r}. Choose from {ALL_DETECTORS} or a .pt checkpoint path.")

    def _detect_frames(self, paths: list[Path]) -> tuple[list[np.ndarray], int, int]:
        """Run batched person detection over all frames, returning `(detections_per_frame, W, H)`."""
        T = len(paths)
        first = read_frame_bgr(paths[0])
        H, W = first.shape[:2]
        dets_per_frame: list[np.ndarray] = []

        if self.backend == "torchvision":
            use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
            amp_dtype = torch.bfloat16 if (use_cuda and has_native_bf16(self.device)) else torch.float16
            with torch.inference_mode():
                for s in range(0, T, self.batch_size):
                    e = min(T, s + self.batch_size)
                    batch_imgs = []
                    for i in range(s, e):
                        bgr = read_frame_bgr(paths[i])
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        t = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device, non_blocking=True).float() / 255.0
                        batch_imgs.append(t)
                    if use_cuda:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            outs = self.model(batch_imgs)
                    else:
                        outs = self.model(batch_imgs)
                    for o in outs:
                        labels = o["labels"]
                        scores = o["scores"]
                        keep = (labels == 1) & (scores >= self.low_conf)
                        if keep.any():
                            b = o["boxes"][keep].float().cpu().numpy()
                            sc = scores[keep].float().cpu().numpy()[:, None]
                            dets_per_frame.append(np.concatenate([b, sc], axis=1).astype(np.float32))
                        else:
                            dets_per_frame.append(np.zeros((0, 5), dtype=np.float32))
            return dets_per_frame, W, H

        if self.backend == "rtdetrv2":
            from PIL import Image

            use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
            with torch.inference_mode():
                for s in range(0, T, self.batch_size):
                    e = min(T, s + self.batch_size)
                    pils = [Image.fromarray(cv2.cvtColor(read_frame_bgr(paths[i]), cv2.COLOR_BGR2RGB)) for i in range(s, e)]
                    inputs = self.processor(images=pils, return_tensors="pt").to(self.device)
                    outputs = self.model(**inputs)
                    sizes = torch.tensor([[H, W]] * (e - s), device=self.device)
                    post = self.processor.post_process_object_detection(outputs, target_sizes=sizes, threshold=self.low_conf)
                    for o in post:
                        keep = o["labels"] == 0  # COCO person = 0 in HuggingFace RT-DETRv2
                        if keep.any():
                            b = o["boxes"][keep].float().cpu().numpy()
                            sc = o["scores"][keep].float().cpu().numpy()[:, None]
                            dets_per_frame.append(np.concatenate([b, sc], axis=1).astype(np.float32))
                        else:
                            dets_per_frame.append(np.zeros((0, 5), dtype=np.float32))
            return dets_per_frame, W, H

        # Legacy optional YOLO backend
        with _preserve_cublas_workspace():
            results = self.model.predict(
                source=[str(p) for p in paths],
                device=self.device,
                conf=self.low_conf,
                classes=[0],
                verbose=False,
                stream=True,
                batch=self.batch_size,
                half=self.device.startswith("cuda"),
            )
            for res in results:
                if res.boxes is None or len(res.boxes) == 0:
                    dets_per_frame.append(np.zeros((0, 5), dtype=np.float32))
                else:
                    xyxy = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                    sc = res.boxes.conf.cpu().numpy().astype(np.float32)[:, None]
                    dets_per_frame.append(np.concatenate([xyxy, sc], axis=1))
        return dets_per_frame, W, H

    def track_people(
        self,
        frame_dir: Path | str,
        max_people: int = 0,
        min_track_frames: int = 10,
        min_box_height_frac: float = 0.12,
    ) -> list[PersonTrack]:
        """Detect and track one or more people across all frames of `frame_dir`."""
        paths = frame_paths(frame_dir)
        if not paths:
            raise RuntimeError(f"No frames found in {frame_dir}")
        dets_per_frame, W, H = self._detect_frames(paths)
        # Use detector-calibrated thresholds (Faster R-CNN scores on real people are typically 0.90-0.999;
        # raising new_track_thresh prevents weak torso fragments from spawning phantom tracks while
        # low_conf=0.20 still holds occluded tracks cleanly in ByteTrack Stage 2!)
        if self.backend == "torchvision":
            high_th = max(self.conf, 0.65)
            new_th = max(high_th + 0.13, 0.78)
        else:
            high_th = max(self.conf, 0.40)
            new_th = min(0.85, high_th + 0.10)
        tracks = run_bytetrack(
            detections_per_frame=dets_per_frame,
            width=W,
            height=H,
            high_thresh=high_th,
            low_thresh=self.low_conf,
            new_track_thresh=new_th,
            match_thresh=0.25,
            track_buffer=30,
            max_interp_gap=18,
            min_track_frames=min_track_frames,
            min_box_height_frac=min_box_height_frac,
            max_people=max_people,
            frame_paths_for_reid=paths,
        )
        if not tracks:
            raise RuntimeError(f"No person detected in {frame_dir}")
        return tracks

    def track_main_person(self, frame_dir: Path | str) -> np.ndarray:
        """Return smoothed (T, 4) float32 bounding boxes [x1, y1, x2, y2] of the main subject."""
        tracks = self.track_people(frame_dir, max_people=1)
        return tracks[0].boxes
