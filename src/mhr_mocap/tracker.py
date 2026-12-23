"""Person detection and temporally smoothed tracking (YOLO11 + ByteTrack)."""

from __future__ import annotations

import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from mhr_mocap.video import frame_paths, read_frame_bgr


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
    # Guarantee non-degenerate boxes
    out[:, 2] = np.maximum(out[:, 2], out[:, 0] + 4.0)
    out[:, 3] = np.maximum(out[:, 3], out[:, 1] + 4.0)
    return out


class PersonTracker:
    """Tracks the primary person across video frames with YOLO11 + ByteTrack."""

    def __init__(self, checkpoint: Path | str, device: str = "cuda", conf: float = 0.35):
        with _preserve_cublas_workspace():
            from ultralytics import YOLO

            self.yolo = YOLO(str(checkpoint))
        self.device = device
        self.conf = conf

    def track_main_person(self, frame_dir: Path | str) -> np.ndarray:
        """Return smoothed (T, 4) float32 bounding boxes [x1, y1, x2, y2] of the main subject."""
        paths = frame_paths(frame_dir)
        T = len(paths)
        first = read_frame_bgr(paths[0])
        H, W = first.shape[:2]

        tracks_frames: dict[int, list[int]] = defaultdict(list)
        tracks_boxes: dict[int, list[np.ndarray]] = defaultdict(list)
        all_frame_boxes: list[np.ndarray | None] = [None] * T
        fallback_boxes: list[np.ndarray | None] = [None] * T

        # Stream frame directory through ByteTrack while preserving cuBLAS workspace config
        with _preserve_cublas_workspace():
            results = self.yolo.track(
                source=str(frame_dir),
                device=self.device,
                conf=self.conf,
                classes=[0],
                verbose=False,
                stream=True,
                batch=8,
                half=self.device.startswith("cuda"),
                persist=False,
                tracker="bytetrack.yaml",
            )
            for fi, res in enumerate(results):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                xyxy = res.boxes.xyxy.cpu().numpy()
                all_frame_boxes[fi] = xyxy
                areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
                fallback_boxes[fi] = xyxy[int(np.argmax(areas))]
                if res.boxes.id is not None:
                    ids = res.boxes.id.int().cpu().tolist()
                    for tid, box in zip(ids, xyxy, strict=True):
                        tracks_frames[tid].append(fi)
                        tracks_boxes[tid].append(box)

        if tracks_frames:
            # Prefer track with highest combined area coverage and frame continuity
            def score(tid: int) -> float:
                b = np.asarray(tracks_boxes[tid])
                area = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])) / (W * H)
                cx = 0.5 * (b[:, 0] + b[:, 2]) / W
                cy = 0.5 * (b[:, 1] + b[:, 3]) / H
                center_weight = 1.0 - 0.3 * np.hypot(cx - 0.5, cy - 0.5)
                return float((area * center_weight).sum())

            best_id = max(tracks_frames, key=score)
            present = np.zeros(T, dtype=bool)
            boxes = np.zeros((T, 4), dtype=np.float32)
            for fi, b in zip(tracks_frames[best_id], tracks_boxes[best_id], strict=True):
                present[fi] = True
                boxes[fi] = b
            # Stitch short identity switches by checking ALL detections on missing frames (not just largest!)
            if not present.all():
                for fi in np.flatnonzero(~present):
                    cands = all_frame_boxes[fi]
                    if cands is None or len(cands) == 0:
                        continue
                    near = np.flatnonzero(present)
                    ref = boxes[near[np.argmin(np.abs(near - fi))]]
                    area_r = max(1.0, float((ref[2] - ref[0]) * (ref[3] - ref[1])))
                    best_iou, best_cand = 0.0, None
                    for cand in cands:
                        ix1, iy1 = max(ref[0], cand[0]), max(ref[1], cand[1])
                        ix2, iy2 = min(ref[2], cand[2]), min(ref[3], cand[3])
                        inter = max(0.0, float(ix2 - ix1)) * max(0.0, float(iy2 - iy1))
                        area_c = max(1.0, float((cand[2] - cand[0]) * (cand[3] - cand[1])))
                        iou = inter / max(1.0, area_r + area_c - inter)
                        if iou > best_iou:
                            best_iou, best_cand = iou, cand
                    if best_cand is not None and best_iou > 0.25:
                        present[fi] = True
                        boxes[fi] = best_cand
            boxes = _interpolate_missing(boxes, present)
        else:
            present = np.array([b is not None for b in fallback_boxes], dtype=bool)
            if not present.any():
                raise RuntimeError(f"No person detected in {frame_dir}")
            boxes = np.zeros((T, 4), dtype=np.float32)
            for fi, b in enumerate(fallback_boxes):
                if b is not None:
                    boxes[fi] = b
            boxes = _interpolate_missing(boxes, present)

        return smooth_boxes(boxes, W, H)
