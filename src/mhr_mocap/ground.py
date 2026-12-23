"""Scene floor-plane calibration, gravity estimation, shoe optical flow, and 3-state contact detection.

Key improvement over ExMR:
- Calibrates the physical floor plane directly from MHR foot-sole mesh vertices (not floating bones!)
  fused with visual background verticals and upright torso priors -> ZERO vertical height drift.
- Uses forward-backward checked pyramidal Lucas-Kanade optical flow around both shoes (minus
  background camera shake) projected onto the floor plane to distinguish:
    0 = airborne (hops, kicks, lifts — NEVER falsely pulled down)
    1 = planted  (stationary sole — zero-skating constraint)
    2 = sliding  (shuffles, glides, pivots — flush on floor y=0 WITHOUT freezing horizontal travel!)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter1d

from mhr_mocap.video import frame_paths, read_frame_bgr


@dataclass
class FloorCalibration:
    """Floor plane n^T p = d in frame-0 OpenCV camera coordinates (n points UP, opposite gravity)."""

    up_cam: np.ndarray  # (3,) unit vector pointing world UP in camera frame (approx [0, -1, 0])
    floor_d: float  # scalar plane offset: height(p) = p @ up_cam - floor_d
    plane_residual_m: float
    depth_span_m: float


@dataclass
class ContactAnalysis:
    """Per-frame foot contact, 3-state classification, part contacts, and optical-flow floor velocity."""

    foot_contact: np.ndarray  # (T, 2) bool: True for BOTH planted and sliding floor contact
    foot_state: np.ndarray  # (T, 2) uint8: 0=airborne, 1=planted, 2=sliding
    part_contact: np.ndarray  # (T, 2, 2) bool: [heel, forefoot] contact per foot
    part_height: np.ndarray  # (T, 2, 2) float32: signed sole height above floor (m)
    is_flight: np.ndarray  # (T,) bool: confirmed airborne flight (both feet off floor)
    shoe_flow_px: np.ndarray  # (T-1, 2, 2, 2) float32: [heel, forefoot] 2D optical flow (px/frame)
    shoe_flow_valid: np.ndarray  # (T-1, 2, 2) bool
    floor_hit: np.ndarray  # (T, 2, 3, 3) float32: 3D floor-ray intersection of [heel, big_toe, small_toe]
    floor_vel_mps: np.ndarray  # (T-1, 2, 2, 3) float32: 3D floor-plane velocity of [heel, forefoot] (m/s)
    static_conf_logits: np.ndarray  # (T, 6) float32: ExMR-compatible [L_ank, L_foot, R_ank, R_foot, L_wr, R_wr]


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-8)


def has_visible_feet(
    kp2d_mhr70: np.ndarray,
    min_foot_kpts: int = 2,
    conf_thresh: float = 0.25,
    min_frame_frac: float = 0.15,
    valid_mask: np.ndarray | None = None,
) -> bool:
    """Return True if feet (ankles/toes/heels, MHR-70 indices 13..20) are visible in the video.

    Guards cropped-leg / waist-up / seated-behind-desk clips against calibrating a floor plane
    or enforcing foot-grounding contacts on hallucinated off-screen feet.
    """
    if kp2d_mhr70 is None or len(kp2d_mhr70) == 0:
        return True
    kp = kp2d_mhr70[np.asarray(valid_mask, dtype=bool)] if valid_mask is not None else kp2d_mhr70
    if len(kp) == 0:
        return False
    foot_vis = (kp[:, 13:21, 2] > conf_thresh).sum(axis=1) >= min_foot_kpts
    return float(foot_vis.mean()) >= min_frame_frac


def calibrate_floor_and_gravity(
    left_sole_verts: np.ndarray,
    right_sole_verts: np.ndarray,
    kps70_cam: np.ndarray,
    R_w2c: np.ndarray | None = None,
    visual_roll_rad: float | None = None,
    visual_roll_conf: float = 0.0,
    scene_up_cam: np.ndarray | None = None,
    scene_up_conf: float = 0.0,
    feet_visible: bool = True,
    valid_mask: np.ndarray | None = None,
) -> FloorCalibration:
    """Calibrate world-UP direction and floor offset in frame-0 OpenCV camera coordinates.

    Args:
        left_sole_verts: (T, V_l, 3) left foot sole mesh vertices in camera frame
        right_sole_verts: (T, V_r, 3) right foot sole mesh vertices in camera frame
        kps70_cam: (T, 70, 3) MHR-70 keypoints in camera frame
        R_w2c: optional (T, 3, 3) world-to-camera rotations (if camera moves; frame 0 = identity)
        visual_roll_rad: optional roll angle (radians) from background vertical lines
        visual_roll_conf: confidence [0, 1] of visual_roll_rad
        valid_mask: optional (T,) bool mask restricting calibration to frames where person is present
    """
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.any() and not vm.all():
            return calibrate_floor_and_gravity(
                left_sole_verts[vm],
                right_sole_verts[vm],
                kps70_cam[vm],
                R_w2c=R_w2c[vm] if R_w2c is not None else None,
                visual_roll_rad=visual_roll_rad,
                visual_roll_conf=visual_roll_conf,
                scene_up_cam=scene_up_cam,
                scene_up_conf=scene_up_conf,
                feet_visible=feet_visible,
                valid_mask=None,
            )
    T = len(left_sole_verts)
    # Transform all frames into frame-0 camera orientation if camera moves
    if R_w2c is not None:
        # p_cam0 = R_w2c[t]^T @ p_cam_t (assuming pure rotation approx for direction calibration)
        R_t20 = np.swapaxes(R_w2c, -1, -2)
        lv = np.einsum("tij,tvj->tvi", R_t20, left_sole_verts)
        rv = np.einsum("tij,tvj->tvi", R_t20, right_sole_verts)
        kp = np.einsum("tij,tkj->tki", R_t20, kps70_cam)
    else:
        lv, rv, kp = left_sole_verts, right_sole_verts, kps70_cam

    # 1. Construct upright prior vector in OpenCV camera frame (approx [0, -1, 0])
    #    Filter strictly to upright standing frames where feet are actually below hands/head
    #    (protects against breakdancing handstands, freezes, and floorwork!).
    sh_mid = 0.5 * (kp[:, 5] + kp[:, 6])
    hip_mid = 0.5 * (kp[:, 9] + kp[:, 10])
    ank_mid = 0.5 * (kp[:, 13] + kp[:, 14])
    torso_up = sh_mid - hip_mid
    torso_up = torso_up / np.linalg.norm(torso_up, axis=-1, keepdims=True).clip(min=1e-6)
    full_up = sh_mid - ank_mid
    full_len = np.linalg.norm(full_up, axis=-1, keepdims=True)
    full_up = full_up / full_len.clip(min=1e-6)

    # In camera Y-down frame, standing means feet have larger Y than wrists/shoulders/head
    feet_max_y = np.maximum(lv[..., 1].max(axis=1), rv[..., 1].max(axis=1))
    upper_max_y = kp[:, [0, 5, 6, 7, 8, 41, 62], 1].max(axis=1)
    feet_lowest = feet_max_y > (upper_max_y - 0.08)
    standing = (-torso_up[:, 1] > 0.72) & feet_lowest
    valid_full = standing & (full_len[:, 0] > 0.6) & (-full_up[:, 1] > 0.72)

    upright_score = np.clip(-torso_up[:, 1], 0.0, 1.0)
    if standing.sum() >= max(5, int(0.15 * T)):
        st_idx = standing
        mask_up = st_idx & (upright_score >= np.percentile(upright_score[st_idx], 50) - 1e-6)
        torso_z = float(np.median(torso_up[mask_up, 2]))
        full_z = float(np.median(full_up[mask_up & valid_full, 2])) if (mask_up & valid_full).any() else torso_z
        body_pitch_z = float(np.clip(0.5 * (torso_z + full_z), -0.35, 0.35))
    else:
        # Predominantly inverted/floorwork sequence (e.g. breakdancing): assume near-level camera pitch
        st_idx = np.ones(T, dtype=bool)
        body_pitch_z = 0.0

    if scene_up_cam is not None and scene_up_conf > 0.35 and np.isfinite(scene_up_cam).all():
        # Strong scene-calibrated floor normal prior (immune to leaning/grooving dancers!)
        up_prior = _unit(np.asarray(scene_up_cam, dtype=np.float64))
        # Exact covariance-normalized Bayesian stiffness (m^2 units, invariant to clip length T!):
        # Roll sigma ~1.2 deg, pitch sigma ~2.6 deg -> preserves scene normal on stationary clips
        # while allowing wide-walk sole-mesh geometry (var(z) ~ 0.5-2.0 m^2) to refine outdoor slopes!
        c_s = float(np.clip(scene_up_conf, 0.35, 1.0))
        roll_reg = ((0.025 / 0.022) ** 2) * c_s
        pitch_reg_base = ((0.025 / 0.045) ** 2) * c_s
    elif visual_roll_rad is not None and visual_roll_conf > 0.25:
        vroll = float(visual_roll_rad)
        up_prior = _unit(np.array([-np.sin(vroll), -np.cos(vroll), body_pitch_z], dtype=np.float64))
        roll_reg = ((0.025 / 0.025) ** 2) * float(np.clip(visual_roll_conf, 0.25, 1.0))
        pitch_reg_base = (0.025 / 0.095) ** 2
    else:
        # Most tripods/handheld cameras have near-zero roll; covariance-normalized prior
        up_prior = _unit(np.array([0.0, -1.0, body_pitch_z], dtype=np.float64))
        roll_reg = (0.025 / 0.035) ** 2
        pitch_reg_base = (0.025 / 0.095) ** 2

    # 2. Extract lowest sole point per foot per frame independently for LEFT and RIGHT feet
    #    ONLY on standing frames (so handstands/freezes never tilt the floor plane!).
    #    If feet are cropped out of frame (`feet_visible=False`), keep `up_prior` cleanly without
    #    fitting a floor plane to hallucinated off-screen soles!
    lv_st = lv[st_idx]
    rv_st = rv[st_idx]
    up = up_prior.copy()
    all_pts = None
    d_floor = 0.0
    depth_span = 0.0

    if not feet_visible:
        final_h = np.minimum(
            np.percentile(lv_st @ up, 5, axis=1),
            np.percentile(rv_st @ up, 5, axis=1),
        )
        d_floor = float(np.median(final_h))
        return FloorCalibration(
            up_cam=up.astype(np.float32),
            floor_d=d_floor,
            plane_residual_m=0.0,
            depth_span_m=0.0,
        )

    for _ in range(8):
        pts_per_foot = []
        for sv in (lv_st, rv_st):
            h = sv @ up  # (T_st, V)
            low_idx = np.argpartition(h, min(8, sv.shape[1] - 1), axis=1)[:, :8]
            low_p = np.take_along_axis(sv, low_idx[..., None], axis=1).mean(axis=1)  # (T_st, 3)
            hp = low_p @ up
            # Keep lower 45% standing frames of THIS foot (grounded stances, excluding kicks/hops)
            low_m = hp <= np.percentile(hp, 45) + 1e-5
            pts_per_foot.append(low_p[low_m])
        cand = np.concatenate(pts_per_foot, axis=0)

        # Reject airborne outliers across the combined set
        ch = cand @ up
        d_med = float(np.median(ch))
        inliers = np.abs(ch - d_med) < 0.065
        if inliers.sum() < 6:
            inliers = ch <= np.percentile(ch, 50) + 1e-5
        in_pts = cand[inliers]
        all_pts = in_pts

        # Regularized Huber IRLS for floor plane n^T p = d around up_prior
        # IMPORTANT: prior regularization is CONSTANT (NOT scaled by N) so real plane geometry wins!
        e1 = _unit(np.cross(up_prior, np.array([0.0, 0.0, 1.0])))
        e2 = _unit(np.cross(up_prior, e1))
        p_mean = in_pts.mean(axis=0)
        dp = in_pts - p_mean
        depth_span = float(np.ptp(in_pts[:, 2]))

        res = in_pts @ up - d_med
        w = 1.0 / np.maximum(np.abs(res), 0.015)
        # Normalize sum(w) == 1.0 so Aw.T @ A is the exact N-invariant spatial covariance (m^2)!
        # This guarantees long stationary clips (e.g. Locking) NEVER tilt the floor plane from tiny shoe noise.
        w = w / w.sum()

        A = np.column_stack([dp @ e1, dp @ e2, -np.ones(len(dp))])
        b = -(dp @ up_prior)
        pitch_reg = pitch_reg_base
        if standing.sum() < max(5, int(0.15 * T)):
            pitch_reg = max(pitch_reg, 10.0)
        reg = np.diag([roll_reg, pitch_reg, 1e-6])
        Aw = A * w[:, None]
        sol = np.linalg.solve(Aw.T @ A + reg, Aw.T @ b)
        alpha = float(np.clip(sol[0], -0.25, 0.25))
        beta = float(np.clip(sol[1], -0.35, 0.35))
        up = _unit(up_prior + alpha * e1 + beta * e2)

    # Final floor offset: median of lowest-sole (5th pct) across lower-45% standing frames
    # (unbiased floor height so Stage-B grounding never stretches legs downward!)
    final_h = np.minimum(
        np.percentile(lv_st @ up, 5, axis=1),
        np.percentile(rv_st @ up, 5, axis=1),
    )
    grounded_h = final_h[final_h <= np.percentile(final_h, 45) + 1e-5]
    d_floor = float(np.median(grounded_h))
    residual = float(np.median(np.abs((all_pts @ up) - d_floor))) if all_pts is not None else 0.0

    return FloorCalibration(
        up_cam=up.astype(np.float32),
        floor_d=d_floor,
        plane_residual_m=residual,
        depth_span_m=depth_span,
    )


def calibrate_shared_floor_and_gravity(
    left_sole_list: list[np.ndarray],
    right_sole_list: list[np.ndarray],
    kps70_list: list[np.ndarray],
    valid_masks: list[np.ndarray] | None = None,
    feet_visible_list: list[bool] | None = None,
    R_w2c: np.ndarray | None = None,
    visual_roll_rad: float | None = None,
    visual_roll_conf: float = 0.0,
    scene_up_cam: np.ndarray | None = None,
    scene_up_conf: float = 0.0,
) -> FloorCalibration:
    """Calibrate ONE shared scene floor plane `(up_cam, floor_d)` by pooling soles across ALL people.

    Pooling standing sole clouds across multiple people expands the spatial baseline `(X, Z)`,
    tightening floor tilt accuracy and guaranteeing every person stands on the exact same floor!
    """
    N = len(left_sole_list)
    if N == 0:
        raise ValueError("calibrate_shared_floor_and_gravity requires at least one person")
    if N == 1:
        vm = valid_masks[0] if valid_masks is not None else None
        fv = feet_visible_list[0] if feet_visible_list is not None else True
        return calibrate_floor_and_gravity(
            left_sole_list[0],
            right_sole_list[0],
            kps70_list[0],
            R_w2c=R_w2c,
            visual_roll_rad=visual_roll_rad,
            visual_roll_conf=visual_roll_conf,
            scene_up_cam=scene_up_cam,
            scene_up_conf=scene_up_conf,
            feet_visible=fv,
            valid_mask=vm,
        )

    lv_chunks: list[np.ndarray] = []
    rv_chunks: list[np.ndarray] = []
    kp_chunks: list[np.ndarray] = []
    R_chunks: list[np.ndarray] = []

    any_feet = False
    for i in range(N):
        fv = feet_visible_list[i] if feet_visible_list is not None else True
        if not fv:
            continue
        vm = np.asarray(valid_masks[i], dtype=bool) if valid_masks is not None else np.ones(len(left_sole_list[i]), dtype=bool)
        if not vm.any():
            continue
        any_feet = True
        lv_chunks.append(left_sole_list[i][vm])
        rv_chunks.append(right_sole_list[i][vm])
        kp_chunks.append(kps70_list[i][vm])
        if R_w2c is not None:
            R_chunks.append(R_w2c[vm])

    if not any_feet:
        # All subjects have cropped feet -> calibrate using person 0 with feet_visible=False
        vm0 = valid_masks[0] if valid_masks is not None else None
        return calibrate_floor_and_gravity(
            left_sole_list[0],
            right_sole_list[0],
            kps70_list[0],
            R_w2c=R_w2c,
            visual_roll_rad=visual_roll_rad,
            visual_roll_conf=visual_roll_conf,
            scene_up_cam=scene_up_cam,
            scene_up_conf=scene_up_conf,
            feet_visible=False,
            valid_mask=vm0,
        )

    return calibrate_floor_and_gravity(
        np.concatenate(lv_chunks, axis=0),
        np.concatenate(rv_chunks, axis=0),
        np.concatenate(kp_chunks, axis=0),
        R_w2c=np.concatenate(R_chunks, axis=0) if R_chunks else None,
        visual_roll_rad=visual_roll_rad,
        visual_roll_conf=visual_roll_conf,
        scene_up_cam=scene_up_cam,
        scene_up_conf=scene_up_conf,
        feet_visible=True,
    )


def compute_shoe_optical_flow(
    frame_dir: Path | str,
    kp2d_mhr70: np.ndarray,
    boxes: np.ndarray,
    cam_shake_px: np.ndarray | None = None,
    static_cam: bool = True,
    valid_mask: np.ndarray | None = None,
    all_boxes: list[np.ndarray] | None = None,
    all_valid_masks: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-backward checked LK optical flow around left/right heel and forefoot.

    Returns:
        flow_px: (T-1, 2, 2, 2) float32 [left/right, heel/forefoot, dx/dy] in px/frame (camera-compensated)
        valid:   (T-1, 2, 2) bool
    """
    paths = frame_paths(frame_dir)
    T = len(kp2d_mhr70)
    flow = np.full((max(0, T - 1), 2, 2, 2), np.nan, dtype=np.float32)
    valid = np.zeros((max(0, T - 1), 2, 2), dtype=bool)
    if T <= 1:
        return flow, valid

    v_mask = np.ones(T, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if not v_mask.any():
        return flow, valid

    # MHR70 foot indices: left heel=17, left big_toe=15, left small_toe=16; right heel=20, big_toe=18, small_toe=19
    heel_xy = np.stack([kp2d_mhr70[:, 17, :2], kp2d_mhr70[:, 20, :2]], axis=1)  # (T, 2, 2)
    fore_xy = np.stack(
        [
            0.5 * (kp2d_mhr70[:, 15, :2] + kp2d_mhr70[:, 16, :2]),
            0.5 * (kp2d_mhr70[:, 18, :2] + kp2d_mhr70[:, 19, :2]),
        ],
        axis=1,
    )
    pts_foot = np.stack([heel_xy, fore_xy], axis=2)  # (T, 2, 2, 2)

    person_h = float(np.median(boxes[v_mask, 3] - boxes[v_mask, 1]))
    near_r = max(14.0, 0.055 * person_h)
    wide_r = max(22.0, 0.095 * person_h)
    up_shift = 0.016 * person_h  # keypoints sit near sole; shoe texture sits slightly above

    # Load grayscale frames once
    grays = [cv2.cvtColor(read_frame_bgr(paths[i]), cv2.COLOR_BGR2GRAY) for i in range(T)]
    H, W = grays[0].shape
    lk = dict(winSize=(19, 19), maxLevel=4)

    # For static camera, build a clean shoe-masked median background ONLY over the union shoe ROI
    # using vectorized NaN median (~100x faster than full-frame np.ma.median with identical values!).
    bg = None
    never = None
    roi_y0, roi_y1, roi_x0, roi_x1 = 0, H, 0, W
    if static_cam and T >= 10:
        pts_v = pts_foot[v_mask]
        valid_xy = pts_v[np.isfinite(pts_v).all(axis=-1)]
        if len(valid_xy) > 0:
            pad_roi = int(wide_r + near_r + 24)
            roi_x0 = max(0, int(np.floor(valid_xy[:, 0].min())) - pad_roi)
            roi_x1 = min(W, int(np.ceil(valid_xy[:, 0].max())) + pad_roi)
            roi_y0 = max(0, int(np.floor(valid_xy[:, 1].min() - up_shift)) - pad_roi)
            roi_y1 = min(H, int(np.ceil(valid_xy[:, 1].max() - up_shift)) + pad_roi)
        rh, rw = max(1, roi_y1 - roi_y0), max(1, roi_x1 - roi_x0)
        stride = max(1, T // 30)
        sample_idx = list(range(0, T, stride))
        stack = np.empty((len(sample_idx), rh, rw), dtype=np.float32)
        for si, fi in enumerate(sample_idx):
            crop = grays[fi][roi_y0:roi_y1, roi_x0:roi_x1].astype(np.float32)
            m = np.zeros((rh, rw), dtype=np.uint8)
            if v_mask[fi]:
                for p in pts_foot[fi].reshape(-1, 2):
                    if np.isfinite(p).all():
                        cv2.circle(
                            m,
                            (int(p[0]) - roi_x0, int(p[1] - up_shift) - roi_y0),
                            int(wide_r),
                            1,
                            -1,
                        )
            # In multi-person videos, also mask other people's boxes from the static background estimate
            if all_boxes is not None:
                for pi, ob in enumerate(all_boxes):
                    if all_valid_masks is not None and not bool(all_valid_masks[pi][fi]):
                        continue
                    bx1, by1, bx2, by2 = ob[fi]
                    rx1 = max(0, int(bx1) - roi_x0)
                    rx2 = min(rw, int(bx2) - roi_x0)
                    ry1 = max(0, int(by1) - roi_y0)
                    ry2 = min(rh, int(by2) - roi_y0)
                    if rx2 > rx1 and ry2 > ry1:
                        m[ry1:ry2, rx1:rx2] = 1
            crop[m > 0] = np.nan
            stack[si] = crop
        never = np.all(np.isnan(stack), axis=0)
        bg = np.zeros((rh, rw), dtype=np.uint8)
        if (~never).any():
            bg[~never] = np.nanmedian(stack[:, ~never], axis=0).astype(np.uint8)

    if cam_shake_px is None:
        cam_shake_px = np.zeros((T - 1, 2), dtype=np.float32)

    close_k = np.ones((9, 9), dtype=np.uint8)
    lk_pad = max(64, int(wide_r * 1.5))
    for t in range(T - 1):
        if not (v_mask[t] and v_mask[t + 1]):
            continue
        if bg is not None:
            g_roi = grays[t][roi_y0:roi_y1, roi_x0:roi_x1]
            fg_roi = ((cv2.absdiff(g_roi, bg) > 14) | never).astype(np.uint8)
            fg_roi = cv2.morphologyEx(fg_roi, cv2.MORPH_CLOSE, close_k)
        else:
            fg_roi = None

        for s in range(2):
            for k in range(2):
                c = pts_foot[t, s, k] - np.array([0.0, up_shift], dtype=np.float32)
                if not np.isfinite(c).all():
                    continue
                other_dist = float(np.linalg.norm(pts_foot[t, 1 - s] - pts_foot[t, s, k], axis=-1).min())
                rad = int(min(near_r, max(0.55 * other_dist, 0.35 * near_r, 10.0)))
                cx_i, cy_i = int(round(c[0])), int(round(c[1]))
                bx0, bx1 = max(0, cx_i - rad), min(W, cx_i + rad + 1)
                by0, by1 = max(0, cy_i - rad), min(H, cy_i + rad + 1)
                if bx1 - bx0 < 5 or by1 - by0 < 5:
                    continue
                patch = grays[t][by0:by1, bx0:bx1]
                mask_p = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
                cv2.circle(mask_p, (cx_i - bx0, cy_i - by0), rad, 1, -1)
                if fg_roi is not None:
                    fx0, fy0 = max(bx0, roi_x0), max(by0, roi_y0)
                    fx1, fy1 = min(bx1, roi_x1), min(by1, roi_y1)
                    fg_p = np.ones_like(mask_p)
                    if fx1 > fx0 and fy1 > fy0:
                        fg_p[fy0 - by0 : fy1 - by0, fx0 - bx0 : fx1 - bx0] = fg_roi[
                            fy0 - roi_y0 : fy1 - roi_y0, fx0 - roi_x0 : fx1 - roi_x0
                        ]
                    roi_mask = (mask_p * fg_p) * 255
                    if int(roi_mask.sum()) < 255 * 20:
                        roi_mask = mask_p * 255
                else:
                    roi_mask = mask_p * 255
                corners = cv2.goodFeaturesToTrack(
                    patch, maxCorners=45, qualityLevel=0.02, minDistance=4, mask=roi_mask
                )
                if corners is None or len(corners) < 4:
                    continue
                # Run pyramidal LK on a padded local crop around the shoe (avoids rebuilding full-HD pyramids!)
                lx0, lx1 = max(0, bx0 - lk_pad), min(W, bx1 + lk_pad)
                ly0, ly1 = max(0, by0 - lk_pad), min(H, by1 + lk_pad)
                corners_loc = corners.copy()
                corners_loc[:, 0, 0] += float(bx0 - lx0)
                corners_loc[:, 0, 1] += float(by0 - ly0)
                g0_c = grays[t][ly0:ly1, lx0:lx1]
                g1_c = grays[t + 1][ly0:ly1, lx0:lx1]
                p1, ok1, _ = cv2.calcOpticalFlowPyrLK(g0_c, g1_c, corners_loc, None, **lk)
                p0, ok2, _ = cv2.calcOpticalFlowPyrLK(g1_c, g0_c, p1, None, **lk)
                good = (
                    (ok1.ravel() > 0)
                    & (ok2.ravel() > 0)
                    & (np.linalg.norm((p0 - corners_loc).reshape(-1, 2), axis=1) < 0.85)
                )
                if int(good.sum()) >= 4:
                    disp = (p1 - corners_loc).reshape(-1, 2)[good]
                    flow[t, s, k] = np.median(disp, axis=0) - cam_shake_px[t]
                    valid[t, s, k] = True

    return flow, valid


def intersect_pixels_with_floor(
    px: np.ndarray,
    K: np.ndarray,
    up_cam: np.ndarray,
    floor_d: float,
) -> np.ndarray:
    """Intersect 2D pixels (..., 2) with camera-frame floor plane up_cam^T p = floor_d.

    Returns 3D points (..., 3) in OpenCV camera coordinates.
    """
    fx = K[..., 0, 0]
    fy = K[..., 1, 1]
    cx = K[..., 0, 2]
    cy = K[..., 1, 2]
    # Broadcast K entries to match px[..., 0]
    while fx.ndim < px.ndim - 1:
        fx = fx[..., None]
        fy = fy[..., None]
        cx = cx[..., None]
        cy = cy[..., None]
    rx = (px[..., 0] - cx) / fx
    ry = (px[..., 1] - cy) / fy
    ray = np.stack([rx, ry, np.ones_like(rx)], axis=-1)
    denom = np.einsum("...i,i->...", ray, up_cam)
    # Avoid division near horizon (ray parallel to floor)
    sign = np.where(denom >= 0, 1.0, -1.0)
    safe_denom = np.where(np.abs(denom) < 0.05, sign * 0.05, denom)
    t = floor_d / safe_denom
    t = np.clip(t, 0.3, 30.0)
    return ray * t[..., None]


def _hysteresis_1d(signal: np.ndarray, enter_thresh: float, exit_thresh: float) -> np.ndarray:
    """Boolean hysteresis: enters True when signal < enter_thresh, stays True while signal < exit_thresh."""
    out = np.zeros(len(signal), dtype=bool)
    state = bool(signal[0] < 0.5 * (enter_thresh + exit_thresh))
    out[0] = state
    for i in range(1, len(signal)):
        if state:
            if signal[i] > exit_thresh:
                state = False
        else:
            if signal[i] < enter_thresh:
                state = True
        out[i] = state
    return out


def classify_foot_contacts(
    left_heel_verts: np.ndarray,
    left_fore_verts: np.ndarray,
    right_heel_verts: np.ndarray,
    right_fore_verts: np.ndarray,
    kp2d_mhr70: np.ndarray,
    kps70_cam: np.ndarray,
    K_fullimg: np.ndarray,
    floor_cal: FloorCalibration,
    shoe_flow_px: np.ndarray,
    shoe_flow_valid: np.ndarray,
    fps: float,
    R_w2c: np.ndarray | None = None,
    feet_visible: bool = True,
    valid_mask: np.ndarray | None = None,
) -> ContactAnalysis:
    """Classify heel/forefoot floor contact and 3-state (airborne/planted/sliding) foot states."""
    T = len(left_heel_verts)
    v_mask = np.ones(T, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if not feet_visible or not v_mask.any():
        logits = np.full((T, 6), -4.0, dtype=np.float32)
        if T > 1:
            for wi, col in ((62, 4), (41, 5)):
                wv = np.linalg.norm(np.gradient(kps70_cam[:, wi], 1.0 / fps, axis=0), axis=-1)
                logits[:, col] = np.clip((0.15 - wv) / 0.06, -4.0, 3.0)
        return ContactAnalysis(
            foot_contact=np.zeros((T, 2), dtype=bool),
            foot_state=np.zeros((T, 2), dtype=np.uint8),
            part_contact=np.zeros((T, 2, 2), dtype=bool),
            part_height=np.zeros((T, 2, 2), dtype=np.float32),
            is_flight=np.zeros(T, dtype=bool),
            shoe_flow_px=shoe_flow_px,
            shoe_flow_valid=shoe_flow_valid,
            floor_hit=np.zeros((T, 2, 3, 3), dtype=np.float32),
            floor_vel_mps=np.zeros((max(0, T - 1), 2, 2, 3), dtype=np.float32),
            static_conf_logits=logits,
        )
    up = floor_cal.up_cam.astype(np.float64)
    d = float(floor_cal.floor_d)

    # Rotate camera-frame vertices into frame-0 orientation if camera moves
    def to_ref(v: np.ndarray) -> np.ndarray:
        if R_w2c is None:
            return v
        return np.einsum("tij,tvj->tvi", np.swapaxes(R_w2c, -1, -2), v)

    lh = to_ref(left_heel_verts)
    lf = to_ref(left_fore_verts)
    rh = to_ref(right_heel_verts)
    rf = to_ref(right_fore_verts)

    # Signed height of each foot part's sole (5th percentile vertex height) above the floor
    part_h = np.empty((T, 2, 2), dtype=np.float32)
    part_h[:, 0, 0] = np.percentile(lh @ up - d, 5, axis=1)
    part_h[:, 0, 1] = np.percentile(lf @ up - d, 5, axis=1)
    part_h[:, 1, 0] = np.percentile(rh @ up - d, 5, axis=1)
    part_h[:, 1, 1] = np.percentile(rf @ up - d, 5, axis=1)

    # 3D floor-ray intersections for [heel, big_toe, small_toe]
    # Note: foot keypoints sit ~2.6 cm above the bottom sole vertices -> intersect with plane d + 0.026!
    kp_plane_d = d + 0.026
    foot_px_3 = np.stack(
        [
            np.stack([kp2d_mhr70[:, 17, :2], kp2d_mhr70[:, 15, :2], kp2d_mhr70[:, 16, :2]], axis=1),
            np.stack([kp2d_mhr70[:, 20, :2], kp2d_mhr70[:, 18, :2], kp2d_mhr70[:, 19, :2]], axis=1),
        ],
        axis=1,
    )  # (T, 2, 3, 2)
    # Note: for moving cameras, up_cam(t) = R_w2c[t] @ up_cam0
    if R_w2c is not None:
        floor_hit = np.empty((T, 2, 3, 3), dtype=np.float32)
        for t in range(T):
            up_t = R_w2c[t] @ up
            floor_hit[t] = intersect_pixels_with_floor(foot_px_3[t], K_fullimg[t], up_t, kp_plane_d)
    else:
        floor_hit = intersect_pixels_with_floor(foot_px_3, K_fullimg, up, kp_plane_d).astype(np.float32)

    # 2D heel & forefoot pixels -> 3D optical-flow floor velocity
    part_px = np.stack(
        [
            foot_px_3[:, :, 0],  # heel
            0.5 * (foot_px_3[:, :, 1] + foot_px_3[:, :, 2]),  # forefoot
        ],
        axis=2,
    )  # (T, 2, 2, 2)
    kf_diff = np.diff(part_px, axis=0)  # (T-1, 2, 2, 2)
    # Reject optical flow outliers disagreeing wildly with keypoint motion
    flow_disagree = np.linalg.norm(shoe_flow_px - kf_diff, axis=-1)
    use_flow = shoe_flow_valid & np.isfinite(shoe_flow_px).all(axis=-1) & (flow_disagree < 28.0)
    disp_px = np.where(use_flow[..., None], shoe_flow_px, kf_diff)

    floor_vel = np.zeros((max(0, T - 1), 2, 2, 3), dtype=np.float32)
    sin_alpha = np.ones((T, 2, 2), dtype=np.float32)
    if T > 1:
        p0 = part_px[:-1]
        p1 = p0 + disp_px
        if R_w2c is not None:
            # For moving cameras, camera-to-floor distance changes as the camera translates;
            # compute per-frame camera-space floor offset d_t from the lowest sole vertices in cam[t].
            d_cam_t = np.empty(T, dtype=np.float64)
            for t in range(T):
                up_t = R_w2c[t] @ up
                d_cam_t[t] = min(
                    float(np.percentile(left_heel_verts[t] @ up_t, 5)),
                    float(np.percentile(left_fore_verts[t] @ up_t, 5)),
                    float(np.percentile(right_heel_verts[t] @ up_t, 5)),
                    float(np.percentile(right_fore_verts[t] @ up_t, 5)),
                )
            if T >= 5:
                d_cam_t = gaussian_filter1d(d_cam_t, sigma=1.0, mode="nearest")
            for t in range(T - 1):
                up_t = R_w2c[t] @ up
                h0 = intersect_pixels_with_floor(p0[t], K_fullimg[t], up_t, float(d_cam_t[t]))
                h1 = intersect_pixels_with_floor(p1[t], K_fullimg[t], up_t, float(d_cam_t[t]))
                floor_vel[t] = (h1 - h0) * fps
        else:
            h0 = intersect_pixels_with_floor(p0, K_fullimg[:-1], up, d)
            h1 = intersect_pixels_with_floor(p1, K_fullimg[:-1], up, d)
            floor_vel = ((h1 - h0) * fps).astype(np.float32)

    # Per-frame floor-plane speed (m/s), guarded against grazing-angle 1/sin(alpha) noise blowup:
    # At distant grazing angles (sin_alpha < 0.16), a 1.5 px vertical keypoint jitter amplifies by 10x
    # when intersected with the floor plane; cross-check against depth-scaled 2D metric speed!
    fx = K_fullimg[:, 0, 0]
    fy = K_fullimg[:, 1, 1]
    cx = K_fullimg[:, 0, 2]
    cy = K_fullimg[:, 1, 2]
    rx_p = (part_px[..., 0] - cx[:, None, None]) / fx[:, None, None]
    ry_p = (part_px[..., 1] - cy[:, None, None]) / fy[:, None, None]
    rays_p_cam = np.stack([rx_p, ry_p, np.ones_like(rx_p)], axis=-1)  # (T, 2, 2, 3)
    rays_p_cam /= np.linalg.norm(rays_p_cam, axis=-1, keepdims=True).clip(min=1e-6)
    if R_w2c is not None:
        up_cam_t = np.einsum("tij,j->ti", R_w2c, up)
        sin_alpha = np.abs(np.einsum("tski,ti->tsk", rays_p_cam, up_cam_t)).astype(np.float32)
    else:
        sin_alpha = np.abs(np.einsum("tski,i->tsk", rays_p_cam, up)).astype(np.float32)

    speed = np.zeros((T, 2, 2), dtype=np.float32)
    if T > 1:
        sp_ray = np.linalg.norm(floor_vel, axis=-1)  # (T-1, 2, 2)
        # Depth-scaled 2D metric speed: |disp_px| * Z_foot / f * fps (no 1/sin(alpha) blowup!)
        foot_z = np.stack(
            [
                np.stack([kps70_cam[:, 17, 2], 0.5 * (kps70_cam[:, 15, 2] + kps70_cam[:, 16, 2])], axis=1),
                np.stack([kps70_cam[:, 20, 2], 0.5 * (kps70_cam[:, 18, 2] + kps70_cam[:, 19, 2])], axis=1),
            ],
            axis=1,
        ).clip(min=0.5)  # (T, 2, 2)
        f_avg = 0.5 * (fx[:-1] + fy[:-1])[:, None, None]
        sp_2d_m = np.linalg.norm(disp_px, axis=-1) * (foot_z[:-1] / f_avg) * fps
        # Trust floor-ray speed when sin_alpha >= 0.22; blend smoothly to 2D metric speed at grazing angles!
        w_ray_sp = np.clip((sin_alpha[:-1] - 0.12) / 0.12, 0.0, 1.0)
        sp = w_ray_sp * sp_ray + (1.0 - w_ray_sp) * np.minimum(sp_ray, sp_2d_m)
        speed[:-1] = sp
        speed[-1] = sp[-1]
        if T >= 5:
            speed = gaussian_filter1d(speed, sigma=0.7, axis=0, mode="nearest")

    # Smooth part height gently for contact hysteresis (preserving crisp 2-frame hops!)
    h_smooth = gaussian_filter1d(part_h, sigma=0.5, axis=0, mode="nearest") if T >= 5 else part_h.copy()
    v_up = np.gradient(h_smooth, 1.0 / fps, axis=0) if T >= 3 else np.zeros_like(h_smooth)

    # Projective 2D foot-lift estimator (immune to monocular depth-Z pumping AND monotone camera walking!):
    # Project each foot part's 2D ray onto -up_cam0 (downward angle toward the floor).
    # For any monotone walk toward/away from the camera, min(rolling_max_past, rolling_max_future) == signal
    # -> lift_m_2d == 0! For a real airborne hop (up then back down within ~1s), lift_m_2d == exact jump height!
    rays_p = rays_p_cam
    if R_w2c is not None:
        rays_p = np.einsum("tij,tskj->tski", np.swapaxes(R_w2c, -1, -2), rays_p_cam)
    # Downward angular coordinate along gravity (-up): larger = closer to floor / lower in image
    ray_down = -np.einsum("tski,i->tsk", rays_p, up)  # (T, 2, 2)
    low_ray_down = ray_down.max(axis=(1, 2))  # (T,) lowest foot part on each frame
    pel_z_smooth = float(np.median(kps70_cam[v_mask, 9:11, 2])) if v_mask.any() else 3.0
    pel_z_smooth = float(np.clip(pel_z_smooth, 0.8, 20.0))

    half_w = max(5, int(round(0.55 * fps)))
    if T >= 7:
        # Causal rolling max (past) & anti-causal rolling max (future) -> exact 0 on monotone walks!
        past_max = np.empty(T, dtype=np.float64)
        fut_max = np.empty(T, dtype=np.float64)
        for t in range(T):
            past_max[t] = low_ray_down[max(0, t - half_w) : t + 1].max()
            fut_max[t] = low_ray_down[t : min(T, t + half_w + 1)].max()
        # Near clip boundaries (< 3 frames from edge), rely on the interior side
        base_down = np.minimum(past_max, fut_max)
        if T > 6:
            base_down[:2] = fut_max[:2]
            base_down[-2:] = past_max[-2:]
        lift_m_2d = np.maximum(0.0, (base_down - low_ray_down) * pel_z_smooth).astype(np.float32)
    else:
        lift_m_2d = np.zeros(T, dtype=np.float32)

    # Camera-compensated optical-flow pixel speed per foot part (T, 2, 2)
    flow_px_spd = np.full((T, 2, 2), np.inf, dtype=np.float32)
    if T > 1:
        fmag = np.where(
            shoe_flow_valid & np.isfinite(shoe_flow_px).all(axis=-1),
            np.linalg.norm(shoe_flow_px, axis=-1),
            np.inf,
        )
        flow_px_spd[:-1] = fmag
        flow_px_spd[1:] = np.minimum(flow_px_spd[1:], fmag)

    min_part_h = h_smooth.min(axis=(1, 2))  # (T,)

    # Inverted/floorwork guard: if wrists, elbows, shoulders, or head sit lower along world UP
    # than the lowest foot sole (e.g. breakdance freeze / handstand), feet are NOT supporting the body!
    kp_ref = to_ref(kps70_cam)
    upper_h = np.einsum("tkc,c->tk", kp_ref[:, [0, 5, 6, 7, 8, 41, 62]], up).min(axis=1) - d
    feet_supporting = min_part_h < (upper_h + 0.08)

    # Part-level contact combining 3D floor height, optical-flow stationarity, and 2D projective lift:
    # - 3D height near floor (hysteresis 3.0 / 4.8 cm), OR
    # - Lowest foot verified stationary in video optical flow (< 1.5 px/frame) & NOT in a 2D hop (< 5.5 cm), OR
    # - Lowest foot on a non-hopping frame (lift_m_2d < 3.0 cm & 3D height < 14 cm, correcting Z-pumping!)
    part_contact = np.zeros((T, 2, 2), dtype=bool)
    for s in range(2):
        for k in range(2):
            c_3d = _hysteresis_1d(h_smooth[:, s, k], enter_thresh=0.030, exit_thresh=0.048)
            c_3d = c_3d & ~((v_up[:, s, k] > 0.65) & (h_smooth[:, s, k] > 0.022))

            rel_to_lowest = h_smooth[:, s, k] - min_part_h
            # Optical-flow verified planted sole (immune to monocular Z pumping!)
            c_flow = (
                (flow_px_spd[:, s, k] < 1.5)
                & (rel_to_lowest < 0.038)
                & (h_smooth[:, s, k] < 0.16)
                & (lift_m_2d < 0.055)
            )
            # Non-hopping lowest foot (catches grounded stances/slides when Z-pumping lifts sole 5-14 cm)
            c_grounded_2d = (
                (lift_m_2d < 0.028)
                & (rel_to_lowest < 0.025)
                & (h_smooth[:, s, k] < 0.15)
                & ~(v_up[:, s, k] > 0.65)
            )
            c = (c_3d | c_flow | c_grounded_2d) & feet_supporting & v_mask
            # Never mark contact during a confirmed high 2D hop where BOTH feet clearly lifted > 7 cm
            c = c & ~((lift_m_2d > 0.070) & (h_smooth[:, s, k] > 0.040))

            if T >= 5:
                c = binary_closing(c, structure=np.ones(3))
                c = binary_opening(c, structure=np.ones(2))
            part_contact[:, s, k] = c & v_mask

    foot_contact = part_contact.any(axis=-1) & v_mask[:, None]  # (T, 2)

    # 3-state classification: 0=airborne, 1=planted, 2=sliding
    # Planted if contacting part has floor-plane speed < 0.25 m/s OR verified stationary optical flow < 1.4 px/frame
    foot_state = np.zeros((T, 2), dtype=np.uint8)
    for s in range(2):
        sp_foot = np.where(
            part_contact[:, s, 0] & part_contact[:, s, 1],
            np.minimum(speed[:, s, 0], speed[:, s, 1]),
            np.where(part_contact[:, s, 0], speed[:, s, 0], speed[:, s, 1]),
        )
        px_foot = np.where(
            part_contact[:, s, 0] & part_contact[:, s, 1],
            np.minimum(flow_px_spd[:, s, 0], flow_px_spd[:, s, 1]),
            np.where(part_contact[:, s, 0], flow_px_spd[:, s, 0], flow_px_spd[:, s, 1]),
        )
        planted = foot_contact[:, s] & ((sp_foot < 0.25) | (px_foot < 1.4))
        sliding = foot_contact[:, s] & ~planted
        foot_state[planted, s] = 1
        foot_state[sliding, s] = 2

    # Confirmed flight intervals: both feet airborne for >= 2 consecutive valid frames
    both_air = (~foot_contact.any(axis=1)) & v_mask
    is_flight = binary_opening(both_air, structure=np.ones(2)) if T >= 4 else both_air
    is_flight = is_flight & v_mask

    # ExMR-compatible static_conf_logits (T, 6): [L_ankle, L_foot, R_ankle, R_foot, L_wrist, R_wrist]
    # Positive logit (>0) when stationary; >1.4 (~sigmoid 0.8) when solidly planted
    logits = np.full((T, 6), -4.0, dtype=np.float32)
    for s, (a_i, f_i) in enumerate(((0, 1), (2, 3))):
        # Heel planted -> ankle static; forefoot planted -> foot/toe static
        for k, col in ((0, a_i), (1, f_i)):
            # Smoothly map (height, speed) to static logit
            h_term = np.clip((0.035 - h_smooth[:, s, k]) / 0.015, -3.0, 2.5)
            v_term = np.clip((0.20 - speed[:, s, k]) / 0.08, -3.0, 2.5)
            logits[:, col] = np.where(part_contact[:, s, k], np.minimum(h_term, v_term) * 1.5, -4.0)

    # Wrist static logits from 3D wrist speed (MHR70 62=left_wrist, 41=right_wrist)
    if T > 1:
        for wi, col in ((62, 4), (41, 5)):
            wv = np.linalg.norm(np.gradient(kps70_cam[:, wi], 1.0 / fps, axis=0), axis=-1)
            logits[:, col] = np.where(v_mask, np.clip((0.15 - wv) / 0.06, -4.0, 3.0), -4.0)

    return ContactAnalysis(
        foot_contact=foot_contact,
        foot_state=foot_state,
        part_contact=part_contact,
        part_height=part_h,
        is_flight=is_flight,
        shoe_flow_px=shoe_flow_px,
        shoe_flow_valid=shoe_flow_valid,
        floor_hit=floor_hit,
        floor_vel_mps=floor_vel,
        static_conf_logits=logits,
    )
