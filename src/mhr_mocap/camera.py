"""Camera intrinsics, architectural gravity estimation, and person-masked visual odometry."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from mhr_mocap.video import frame_paths, read_frame_bgr


def estimate_K(width: int, height: int, f_mm: float | None = None) -> np.ndarray:
    """Pinhole camera matrix K (3, 3). Default diagonal FOV ~53 deg (43.3mm full-frame eq)."""
    diag = float(np.hypot(width, height))
    if f_mm is not None:
        focal = diag / float(np.hypot(36.0, 24.0)) * float(f_mm)
    else:
        focal = diag
    return np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def _boxes_at_frame(
    boxes: np.ndarray | list[np.ndarray] | None,
    fi: int,
    valid_masks: list[np.ndarray] | np.ndarray | None = None,
) -> list[np.ndarray]:
    """Return list of all active [x1, y1, x2, y2] person boxes at frame `fi`."""
    if boxes is None:
        return []
    if isinstance(boxes, np.ndarray):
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


def estimate_visual_roll_from_verticals(
    frame_dir: Path | str,
    boxes: np.ndarray | list[np.ndarray],
    num_samples: int = 8,
    valid_masks: list[np.ndarray] | np.ndarray | None = None,
) -> tuple[float | None, float]:
    """Estimate camera roll angle (radians) from background vertical architectural lines.

    Masks out all tracked person bounding boxes so limbs/clothing never pollute background lines.
    Returns (roll_rad_or_None, confidence_0_to_1).
    """
    paths = frame_paths(frame_dir)
    T = len(paths)
    idxs = np.linspace(0, T - 1, min(num_samples, T), dtype=int)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    angles, weights = [], []

    for fi in idxs:
        gray = cv2.cvtColor(read_frame_bgr(paths[fi]), cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        padded_boxes: list[tuple[int, int, int, int]] = []
        for b in _boxes_at_frame(boxes, int(fi), valid_masks=valid_masks):
            x1, y1, x2, y2 = b
            pad = 0.12 * max(x2 - x1, y2 - y1)
            padded_boxes.append((max(0, int(x1 - pad)), max(0, int(y1 - pad)), min(W, int(x2 + pad)), min(H, int(y2 + pad))))
        lines = lsd.detect(gray)[0]
        if lines is None or len(lines) == 0:
            continue
        min_len = 0.05 * max(H, W)
        for seg in np.asarray(lines, dtype=np.float32).reshape(-1, 4):
            ax, ay, bx, by = seg
            cx, cy = 0.5 * (ax + bx), 0.5 * (ay + by)
            if any(mx1 <= cx <= mx2 and my1 <= cy <= my2 for mx1, my1, mx2, my2 in padded_boxes):
                continue
            dx, dy = bx - ax, by - ay
            length = float(np.hypot(dx, dy))
            if length < min_len:
                continue
            # Within ~15 degrees of vertical in image
            if abs(dy) > 3.7 * abs(dx):
                if dy < 0:
                    dx, dy = -dx, -dy
                angles.append(np.arctan2(dx, dy))
                weights.append(length)

    if len(angles) < 12:
        return None, 0.0

    ang = np.asarray(angles, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    # Weighted median + MAD consistency check
    order = np.argsort(ang)
    cdf = np.cumsum(w[order]) / np.sum(w)
    med = float(ang[order[np.searchsorted(cdf, 0.5)]])
    inliers = np.abs(ang - med) < np.radians(2.0)
    inlier_frac = float(w[inliers].sum() / w.sum())
    if inliers.sum() < 8 or inlier_frac < 0.45:
        return None, 0.0
    roll = float(np.average(ang[inliers], weights=w[inliers]))
    conf = float(np.clip(inlier_frac * min(1.0, inliers.sum() / 40.0), 0.0, 1.0))
    return roll, conf


def estimate_camera_rotations_masked(
    frame_dir: Path | str,
    boxes: np.ndarray | list[np.ndarray],
    K: np.ndarray,
    step: int = 4,
    scale: float = 0.5,
    valid_masks: list[np.ndarray] | np.ndarray | None = None,
) -> np.ndarray:
    """Estimate world-to-camera rotations R_w2c (T, 3, 3) with the moving person masked out!

    Fixes ExMR's SimpleVO flaw where SIFT matches on the dancing person corrupt camera rotation.
    Uses pycolmap calibrated essential-matrix estimation with SLERP interpolation.
    """
    import pycolmap

    paths = frame_paths(frame_dir)
    T = len(paths)
    if T <= 1:
        return np.eye(3, dtype=np.float32)[None]

    sample_idxs = sorted({*range(0, T, step), T - 1})
    first = read_frame_bgr(paths[0])
    H0, W0 = first.shape[:2]
    H, W = int(round(H0 * scale)), int(round(W0 * scale))
    fx = float(K[0, 0]) * (W / W0)
    cx = float(K[0, 2]) * (W / W0)
    cy = float(K[1, 2]) * (H / H0)

    pycolmap.set_random_seed(0)
    cv2.setRNGSeed(0)
    camera = pycolmap.Camera(
        camera_id=0,
        model="SIMPLE_PINHOLE",
        width=W,
        height=H,
        params=[fx, cx, cy],
    )
    options = pycolmap.TwoViewGeometryOptions(
        min_num_inliers=12,
        min_E_F_inlier_ratio=0.75,
        max_H_inlier_ratio=0.92,
        compute_relative_pose=True,
    )
    sift = cv2.SIFT_create(nfeatures=2000)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))

    def extract_bg_features(fi: int):
        img = read_frame_bgr(paths[fi])
        small = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask = np.full((H, W), 255, dtype=np.uint8)
        scale_xy = np.array([W / W0, H / H0, W / W0, H / H0], dtype=np.float32)
        for b in _boxes_at_frame(boxes, fi, valid_masks=valid_masks):
            x1, y1, x2, y2 = b * scale_xy
            pad = 0.15 * max(x2 - x1, y2 - y1)
            mask[
                max(0, int(y1 - pad)) : min(H, int(y2 + pad)),
                max(0, int(x1 - pad)) : min(W, int(x2 + pad)),
            ] = 0
        kp, des = sift.detectAndCompute(gray, mask)
        return kp, des

    R_samples = [np.eye(3, dtype=np.float64)]
    prev_kp, prev_des = extract_bg_features(sample_idxs[0])

    for fi in sample_idxs[1:]:
        cur_kp, cur_des = extract_bg_features(fi)
        R_delta = np.eye(3, dtype=np.float64)
        if prev_des is not None and cur_des is not None and len(prev_des) >= 12 and len(cur_des) >= 12:
            raw = flann.knnMatch(prev_des, cur_des, k=2)
            good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < 0.72 * n.distance]
            if len(good) >= 12:
                pts0 = np.float64([prev_kp[m.queryIdx].pt for m in good])
                pts1 = np.float64([cur_kp[m.trainIdx].pt for m in good])
                # Skip if median pixel shift is tiny (<0.4 px -> camera is practically static)
                if np.median(np.linalg.norm(pts1 - pts0, axis=1)) > 0.4:
                    matches = np.stack([np.arange(len(good)), np.arange(len(good))], axis=-1)
                    ans = pycolmap.estimate_calibrated_two_view_geometry(
                        camera, pts0, camera, pts1, matches=matches, options=options
                    )
                    if ans.cam2_from_cam1 is not None:
                        M = ans.cam2_from_cam1.matrix()
                        R_cand = M[:3, :3]
                        # Reject extreme RANSAC outliers (>15 deg per step)
                        ang = float(np.linalg.norm(Rotation.from_matrix(R_cand).as_rotvec()))
                        if np.isfinite(ang) and ang < np.radians(15.0):
                            R_delta = R_cand
        R_samples.append(R_delta @ R_samples[-1])
        prev_kp, prev_des = cur_kp, cur_des

    # SLERP interpolate to all T frames
    rots = Rotation.from_matrix(np.stack(R_samples, axis=0))
    slerp = Slerp(np.asarray(sample_idxs, dtype=np.float64), rots)
    R_all = slerp(np.arange(T, dtype=np.float64)).as_matrix().astype(np.float32)
    return R_all


def _shortest_arc_rot(u_from: np.ndarray, u_to: np.ndarray) -> np.ndarray:
    """Minimal-angle proper SO(3) rotation mapping unit vector u_from -> u_to (zero yaw twist!)."""
    a = u_from / max(float(np.linalg.norm(u_from)), 1e-8)
    b = u_to / max(float(np.linalg.norm(u_to)), 1e-8)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-7:
        return np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    if s < 1e-7:
        return np.eye(3, dtype=np.float64)
    axis = v / s
    ang = float(np.arctan2(s, c))
    return Rotation.from_rotvec(axis * ang).as_matrix()


def anchor_rotations_to_scene_gravity(
    R_w2c: np.ndarray,
    kf_idxs: np.ndarray,
    kf_ups: np.ndarray,
    kf_confs: np.ndarray,
    min_conf: float = 0.40,
    max_corr_deg: float = 20.0,
) -> np.ndarray:
    """Eliminate accumulated VO pitch/roll horizon drift using keyframe scene floor normals.

    Preserves VO's high-frequency yaw while smoothly aligning each frame's predicted world-UP
    (R_w2c[t] @ up0) to the scene-measured gravity vector via shortest-arc tilt corrections.
    """
    T = len(R_w2c)
    if T <= 1 or len(kf_idxs) < 2:
        return R_w2c
    valid = (kf_confs >= min_conf) & np.isfinite(kf_ups).all(axis=-1)
    if int(valid.sum()) < 2:
        return R_w2c

    v_idx = kf_idxs[valid].astype(np.int64)
    v_ups = kf_ups[valid].astype(np.float64)
    v_ups /= np.linalg.norm(v_ups, axis=-1, keepdims=True).clip(min=1e-8)

    # Express frame-0 world-UP from the earliest valid keyframe rotated back to frame 0
    up0 = R_w2c[v_idx[0]].astype(np.float64).T @ v_ups[0]
    up0 /= max(float(np.linalg.norm(up0)), 1e-8)

    # Compute shortest-arc tilt correction dR_tilt at each valid keyframe (zero yaw change!)
    corr_rots = []
    for fi, u_obs in zip(v_idx, v_ups, strict=True):
        u_vo = R_w2c[fi].astype(np.float64) @ up0
        dR = _shortest_arc_rot(u_vo, u_obs)
        ang = float(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec()))
        if ang > np.radians(max_corr_deg):
            dR = np.eye(3, dtype=np.float64)
        corr_rots.append(dR)

    # Pad endpoints so SLERP covers [0, T-1] smoothly
    k_times = list(v_idx.astype(np.float64))
    k_mats = list(corr_rots)
    if k_times[0] > 0:
        k_times.insert(0, 0.0)
        k_mats.insert(0, k_mats[0])
    if k_times[-1] < T - 1:
        k_times.append(float(T - 1))
        k_mats.append(k_mats[-1])

    slerp = Slerp(np.asarray(k_times, dtype=np.float64), Rotation.from_matrix(np.stack(k_mats, axis=0)))
    dR_all = slerp(np.arange(T, dtype=np.float64)).as_matrix()
    R_anchored = np.einsum("tij,tjk->tik", dR_all, R_w2c.astype(np.float64))
    # Re-normalize so frame 0 stays identity: R_new[t] = R_anchored[t] @ R_anchored[0]^T
    R0_T = R_anchored[0].T
    R_anchored = np.einsum("tij,jk->tik", R_anchored, R0_T)
    return R_anchored.astype(np.float32)


def detect_background_pixel_shake(
    frame_dir: Path | str,
    boxes: np.ndarray | list[np.ndarray],
    max_frames: int | None = None,
    valid_masks: list[np.ndarray] | np.ndarray | None = None,
) -> np.ndarray:
    """Measure per-frame 2D background pixel translation (T-1, 2) via spatially-binned LK flow.

    Used to compensate subtle residual camera shake when computing shoe optical flow.
    """
    paths = frame_paths(frame_dir)
    T = min(len(paths), max_frames) if max_frames else len(paths)
    if T <= 1:
        return np.zeros((0, 2), dtype=np.float32)

    lk = dict(winSize=(19, 19), maxLevel=4)
    cam_flow = np.zeros((T - 1, 2), dtype=np.float32)
    prev = cv2.cvtColor(read_frame_bgr(paths[0]), cv2.COLOR_BGR2GRAY)
    H, W = prev.shape

    for t in range(T - 1):
        nxt = cv2.cvtColor(read_frame_bgr(paths[t + 1]), cv2.COLOR_BGR2GRAY)
        mask = np.full((H, W), 255, dtype=np.uint8)
        for b in _boxes_at_frame(boxes, t, valid_masks=valid_masks):
            x1, y1, x2, y2 = b
            pad = 0.14 * max(x2 - x1, y2 - y1)
            mask[
                max(0, int(y1 - pad)) : min(H, int(y2 + pad)),
                max(0, int(x1 - pad)) : min(W, int(x2 + pad)),
            ] = 0
        pts = cv2.goodFeaturesToTrack(prev, maxCorners=80, qualityLevel=0.02, minDistance=8, mask=mask)
        if pts is not None and len(pts) >= 6:
            p1, ok1, _ = cv2.calcOpticalFlowPyrLK(prev, nxt, pts, None, **lk)
            p0, ok2, _ = cv2.calcOpticalFlowPyrLK(nxt, prev, p1, None, **lk)
            good = (
                (ok1.ravel() > 0)
                & (ok2.ravel() > 0)
                & (np.linalg.norm((p0 - pts).reshape(-1, 2), axis=1) < 0.8)
            )
            if good.sum() >= 6:
                d = (p1 - pts).reshape(-1, 2)[good]
                xy = pts.reshape(-1, 2)[good]
                cell_sz = max(32.0, 0.12 * max(H, W))
                cells = (xy // cell_sz).astype(int)
                votes = [np.median(d[(cells == c).all(1)], axis=0) for c in np.unique(cells, axis=0)]
                if votes:
                    cam_flow[t] = np.median(votes, axis=0)
        prev = nxt
    return cam_flow
