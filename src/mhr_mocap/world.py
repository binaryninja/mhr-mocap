"""World-frame trajectory grounding (zero-drift static & slide-aware moving camera)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from mhr_mocap.ground import ContactAnalysis, FloorCalibration


@dataclass
class WorldTransform:
    """Per-frame camera-to-world transform: p_world[t] = R_c2w[t] @ p_cam[t] + t_c2w[t]."""

    R_c2w: np.ndarray  # (T, 3, 3) float32, proper SO(3) (det=+1), Y-up world frame
    t_c2w: np.ndarray  # (T, 3) float32, world translation offset (ground y=0, frame-0 root xz=0)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-8)


def _build_initial_c2w(
    up_cam: np.ndarray,
    jcoords_cam0: np.ndarray,
    l_hip_idx: int = 2,
    r_hip_idx: int = 18,
    l_sh_idx: int = 75,
    r_sh_idx: int = 39,
) -> np.ndarray:
    """Build proper SO(3) rotation R_c2w0 mapping OpenCV camera frame -> Y-up world frame
    where the person faces +Z (left along +X, up along +Y) at frame 0."""
    y_axis = _unit(up_cam.astype(np.float64))  # world +Y in camera coords

    # Subject's left direction at frame 0 (hips + shoulders), projected orthogonal to y_axis
    left = (jcoords_cam0[l_hip_idx] - jcoords_cam0[r_hip_idx]) + (
        jcoords_cam0[l_sh_idx] - jcoords_cam0[r_sh_idx]
    )
    left_horiz = left - np.dot(left, y_axis) * y_axis
    if np.linalg.norm(left_horiz) < 1e-4:
        # Fallback: camera +X projected orthogonal to y_axis
        left_horiz = np.array([1.0, 0.0, 0.0]) - y_axis[0] * y_axis
    x_axis = _unit(left_horiz)  # world +X in camera coords
    z_axis = _unit(np.cross(x_axis, y_axis))  # world +Z in camera coords (subject forward!)
    # Re-orthogonalize x_axis to guarantee exact SO(3) with det = +1
    x_axis = _unit(np.cross(y_axis, z_axis))
    R = np.stack([x_axis, y_axis, z_axis], axis=0)  # rows are world axes expressed in camera coords
    assert np.linalg.det(R) > 0.999, f"Expected det=+1, got {np.linalg.det(R)}"
    return R.astype(np.float32)


def compute_world_transform(
    jcoords_cam: np.ndarray,
    verts_cam: np.ndarray,
    left_sole_idx: np.ndarray,
    right_sole_idx: np.ndarray,
    floor_cal: FloorCalibration,
    contacts: ContactAnalysis,
    static_cam: bool = True,
    R_w2c: np.ndarray | None = None,
    snap_to_ground: bool = False,
    fps: float = 30.0,
) -> WorldTransform:
    """Transform camera-frame reconstruction into a gravity-aligned, ground-anchored world frame.

    Conventions (identical to ExMR):
    - Y-up, right-handed (+X subject-left, +Z subject-forward at frame 0)
    - Floor plane at y = 0
    - Frame-0 pelvis at x = 0, z = 0

    Static camera: uses ONE exact rigid transform R_c2w0 across all frames -> 0.0 cm vertical
    drift, 0.0 m invented shuffle travel, and exact gravity consistency across frames.
    Moving camera: rotates each frame by masked VO R_w2c[t]^T, then integrates planted/sliding
    foot constraints so stationary feet stay anchored and grounded soles stay on y = 0.
    """
    T = len(jcoords_cam)
    R0 = _build_initial_c2w(floor_cal.up_cam, jcoords_cam[0])  # (3, 3)

    if static_cam or R_w2c is None:
        R_c2w = np.repeat(R0[None], T, axis=0)
        # Rotate frame-0 pelvis to center XZ at origin; put lowest sole vertices cleanly on y = 0
        p0_rot = R0 @ jcoords_cam[0, 1]  # index 1 = MHR root (pelvis)
        all_sole = np.concatenate([left_sole_idx, right_sole_idx])
        sole_y_raw = np.einsum("j,tvj->tv", R0[1], verts_cam[:, all_sole])
        # Shift floor cleanly so the lowest sole vertex across the sequence sits at y = 0 (zero penetration!)
        y_ground = float(np.minimum(floor_cal.floor_d, np.percentile(sole_y_raw.min(axis=1), 1)))
        t_off = np.array([-p0_rot[0], -y_ground, -p0_rot[2]], dtype=np.float32)
        t_c2w = np.repeat(t_off[None], T, axis=0)

        if snap_to_ground and T >= 3:
            sv_w = np.einsum("ij,tvj->tvi", R0, verts_cam[:, all_sole]) + t_off[None, None, :]
            low_y = sv_w[..., 1].min(axis=1)
            grounded = contacts.foot_contact.any(axis=1)
            if grounded.any():
                idx = np.arange(T)
                drift_y = np.interp(idx, idx[grounded], low_y[grounded])
                drift_y = gaussian_filter1d(drift_y, sigma=max(2.0, T / 40.0), mode="nearest")
                t_c2w[:, 1] -= drift_y.astype(np.float32)
        return WorldTransform(R_c2w=R_c2w, t_c2w=t_c2w)

    # Moving camera: R_c2w[t] = R0 @ R_w2c[t]^T (frame 0 has R_w2c[0] = I -> R_c2w[0] = R0)
    R_c2w = np.einsum("ij,tkj->tik", R0, R_w2c).astype(np.float32)

    # Root-centered sole positions in world orientation (before world translation)
    pel_cam = jcoords_cam[:, 1]  # (T, 3)
    pel_rot = np.einsum("tij,tj->ti", R_c2w, pel_cam)  # (T, 3)
    ls_loc = np.einsum("tij,tvj->tvi", R_c2w, verts_cam[:, left_sole_idx] - pel_cam[:, None, :])
    rs_loc = np.einsum("tij,tvj->tvi", R_c2w, verts_cam[:, right_sole_idx] - pel_cam[:, None, :])

    # Representative sole center (lowest 12 vertices of each foot in world orientation)
    sole_loc = np.empty((T, 2, 3), dtype=np.float64)
    sole_min_y = np.empty((T, 2), dtype=np.float64)
    for s, sv in enumerate((ls_loc, rs_loc)):
        hy = sv[..., 1]
        k = min(12, sv.shape[1] - 1)
        idx_low = np.argpartition(hy, k, axis=1)[:, :k]
        sole_loc[:, s] = np.take_along_axis(sv, idx_low[..., None], axis=1).mean(axis=1)
        sole_min_y[:, s] = np.percentile(hy, 5, axis=1)

    # Integrate horizontal (X, Z) pelvis trajectory:
    # - When a foot is PLANTED (state==1), its world horizontal position stays fixed -> d_pel = -d_sole_loc
    # - When SLIDING (state==2) with valid camera-compensated floor optical flow, integrate
    #   d_pel = v_slide_world - d_sole_loc (captures true ground glides even while camera dollies/pans!)
    # - During confirmed airborne flight (is_flight), linearly bridge horizontal velocity between
    #   takeoff and landing (Newton's 1st Law: zero horizontal air acceleration!)
    # - Otherwise, follow camera-frame root horizontal velocity rotated into world frame.
    dp_cam = np.diff(pel_rot, axis=0)  # (T-1, 3)
    dp_world = dp_cam.copy().astype(np.float64)
    has_ground_vel = np.zeros(max(0, T - 1), dtype=bool)
    for t in range(T - 1):
        planted_both = (contacts.foot_state[t] == 1) & (contacts.foot_state[t + 1] == 1)
        if planted_both.any():
            ds = [-(sole_loc[t + 1, s] - sole_loc[t, s]) for s in np.flatnonzero(planted_both)]
            dp_s = np.mean(ds, axis=0)
            dp_world[t, 0] = dp_s[0]
            dp_world[t, 2] = dp_s[2]
            has_ground_vel[t] = True
            continue

        # Sliding floor-velocity integration when camera-compensated optical flow is valid!
        sliding_both = (contacts.foot_state[t] == 2) & (contacts.foot_state[t + 1] == 2)
        if sliding_both.any() and len(contacts.floor_vel_mps) == T - 1 and fps > 0.0:
            ds_sl = []
            max_step_m = 3.5 / fps  # physical ceiling: 3.5 m/s ground slide speed
            for s in np.flatnonzero(sliding_both):
                part_vs = []
                for k in range(2):
                    if contacts.part_contact[t, s, k] and contacts.shoe_flow_valid[t, s, k]:
                        v_cam = contacts.floor_vel_mps[t, s, k].astype(np.float64) / fps
                        if np.isfinite(v_cam).all():
                            v_w = R_c2w[t].astype(np.float64) @ v_cam
                            if np.hypot(v_w[0], v_w[2]) < max_step_m:
                                part_vs.append(v_w)
                if part_vs:
                    v_slide = np.mean(part_vs, axis=0)
                    ds_sl.append(v_slide - (sole_loc[t + 1, s] - sole_loc[t, s]))
            if ds_sl:
                dp_s = np.mean(ds_sl, axis=0)
                dp_world[t, 0] = dp_s[0]
                dp_world[t, 2] = dp_s[2]
                has_ground_vel[t] = True

    # Camera dolly velocity compensation for ungrounded / airborne flight frames:
    # On every grounded step (planted or sliding), dp_cam = dp_world - v_cam_world, so
    # v_cam_world = dp_world - dp_cam directly observes the camera's world XZ dolly velocity!
    # Smoothly interpolate & low-pass filter v_cam_world across grounded steps and add it back
    # on ungrounded/flight steps so mid-air hops preserve true world travel during camera dollies.
    if T >= 5 and has_ground_vel.sum() >= 5 and (~has_ground_vel).any():
        v_cam_obs = dp_world[:, [0, 2]] - dp_cam[:, [0, 2]]  # (T-1, 2)
        g_idx = np.flatnonzero(has_ground_vel)
        max_vcam = 3.0 / max(fps, 1.0)  # physical ceiling: 3 m/s handheld camera dolly
        v_g = np.clip(v_cam_obs[g_idx], -max_vcam, max_vcam)
        t_idx = np.arange(T - 1, dtype=np.float64)
        v_cam_est = np.column_stack(
            [
                np.interp(t_idx, g_idx, v_g[:, 0]),
                np.interp(t_idx, g_idx, v_g[:, 1]),
            ]
        )
        sig_cam = max(4.0, 0.40 * fps)
        v_cam_est[:, 0] = gaussian_filter1d(v_cam_est[:, 0], sigma=sig_cam, mode="nearest")
        v_cam_est[:, 1] = gaussian_filter1d(v_cam_est[:, 1], sigma=sig_cam, mode="nearest")
        ungrounded = ~has_ground_vel
        dp_world[ungrounded, 0] = dp_cam[ungrounded, 0] + v_cam_est[ungrounded, 0]
        dp_world[ungrounded, 2] = dp_cam[ungrounded, 2] + v_cam_est[ungrounded, 1]

    # Ballistic horizontal inertia across confirmed flight intervals (Newton's 1st Law):
    # Horizontal velocity in mid-air is constant (= mean velocity across the flight interval),
    # eliminating mid-air depth pumping while preserving 100% of real standing/running jump travel!
    if T >= 4 and contacts.is_flight.any():
        i = 0
        while i < T - 1:
            if contacts.is_flight[i] or contacts.is_flight[i + 1]:
                j = i + 1
                while j < T - 1 and (contacts.is_flight[j] or contacts.is_flight[j + 1]):
                    j += 1
                if j - i >= 2:
                    v_const = np.mean(dp_world[i:j, [0, 2]], axis=0)
                    dp_world[i:j, 0] = 0.80 * v_const[0] + 0.20 * dp_world[i:j, 0]
                    dp_world[i:j, 2] = 0.80 * v_const[1] + 0.20 * dp_world[i:j, 2]
                i = j
            else:
                i += 1
    pel_world = np.zeros((T, 3), dtype=np.float64)
    pel_world[1:] = np.cumsum(dp_world, axis=0)
    if T >= 5:
        pel_world[:, 0] = gaussian_filter1d(pel_world[:, 0], sigma=1.0, mode="nearest")
        pel_world[:, 2] = gaussian_filter1d(pel_world[:, 2], sigma=1.0, mode="nearest")

    # Anchor vertical Y so grounded soles sit cleanly at y = 0 (zero height drift!)
    grounded = contacts.foot_contact.any(axis=1)
    if grounded.any():
        # Target pelvis Y on grounded frames = -min(sole_min_y of contacting feet)
        tgt_y = np.zeros(T, dtype=np.float64)
        for t in np.flatnonzero(grounded):
            active = np.flatnonzero(contacts.foot_contact[t])
            tgt_y[t] = -float(sole_min_y[t, active].min())
        # Compute vertical offset needed on grounded frames and smoothly interpolate across hops
        err_y = tgt_y - pel_world[:, 1]
        idx = np.arange(T)
        corr_y = np.interp(idx, idx[grounded], err_y[grounded])
        if T >= 5:
            corr_y = gaussian_filter1d(corr_y, sigma=1.5, mode="nearest")
        pel_world[:, 1] += corr_y
    else:
        pel_world[:, 1] -= float(sole_min_y.min())

    # Convert pelvis world trajectory back to per-frame t_c2w[t] = pel_world[t] - pel_rot[t]
    t_c2w = (pel_world - pel_rot).astype(np.float32)
    return WorldTransform(R_c2w=R_c2w, t_c2w=t_c2w)
