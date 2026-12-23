"""Standalone unit and physics contract tests for `mhr_mocap` core modules."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from mhr_mocap.camera import anchor_rotations_to_scene_gravity, estimate_K
from mhr_mocap.export import resample_motion, save_amass, save_bvh, save_results
from mhr_mocap.ground import (
    ContactAnalysis,
    FloorCalibration,
    calibrate_floor_and_gravity,
    classify_foot_contacts,
    intersect_pixels_with_floor,
)
from mhr_mocap.mapping import JOINT_NAMES_76, SMPLX_55_PARENTS, project_joints_2d
from mhr_mocap.mhr_model import (
    rot6d_to_zyx_euler,
    rotmat_to_rot6d,
    rotmat_to_zyx_euler,
    zyx_euler_to_rotmat,
)
from mhr_mocap.world import compute_world_transform


def _parse_bvh_and_fk(bvh_path: Path) -> tuple[list[str], np.ndarray]:
    """Independent BVH parser + forward kinematics verifier returning (names, (T, J, 3) meters)."""
    text = bvh_path.read_text(encoding="utf-8")
    hier, mot = text.split("MOTION\n", 1)
    lines = [ln.strip() for ln in hier.splitlines() if ln.strip()]

    names: list[str] = []
    parents: list[int] = []
    offsets: list[np.ndarray] = []
    orders: list[str] = []
    stack = [-1]
    in_end = False
    for line in lines:
        tok = line.split()
        if tok[0] in ("ROOT", "JOINT"):
            idx = len(names)
            names.append(tok[1])
            parents.append(stack[-1])
            offsets.append(np.zeros(3))
            orders.append("XYZ")
            stack.append(idx)
            in_end = False
        elif tok[0] == "End":
            in_end = True
            stack.append(-2)
        elif tok[0] == "OFFSET" and not in_end:
            offsets[stack[-1]] = np.array([float(x) for x in tok[1:4]]) / 100.0
        elif tok[0] == "CHANNELS" and not in_end:
            rot_ch = [c[0] for c in tok[2:] if c.endswith("rotation")]
            orders[stack[-1]] = "".join(rot_ch)
        elif tok[0] == "}":
            popped = stack.pop()
            if popped == -2:
                in_end = False

    mlines = mot.splitlines()
    n_frames = int(mlines[0].split(":")[1])
    rows = np.array([[float(x) for x in r.split()] for r in mlines[2:] if r.strip()])
    assert len(rows) == n_frames
    assert np.isfinite(rows).all()

    J = len(names)
    pos = np.zeros((n_frames, J, 3), dtype=np.float64)
    rot = np.zeros((n_frames, J, 3, 3), dtype=np.float64)
    for t in range(n_frames):
        pos[t, 0] = rows[t, :3] / 100.0
        for j in range(J):
            ang = rows[t, 3 + 3 * j : 6 + 3 * j]
            Rj = R.from_euler(orders[j], ang, degrees=True).as_matrix()
            if j == 0:
                rot[t, 0] = Rj
            else:
                p = parents[j]
                rot[t, j] = rot[t, p] @ Rj
                pos[t, j] = pos[t, p] + rot[t, p] @ offsets[j]
    return names, pos


def test_camera_intrinsics_and_floor_ray_intersection():
    K = estimate_K(1920, 1080)
    assert K.shape == (3, 3)
    assert np.isclose(K[0, 2], 960.0) and np.isclose(K[1, 2], 540.0)

    # Floor plane at y_cam = +1.2 m (OpenCV Y-down -> up_cam = [0, -1, 0], floor_d = -1.2)
    up_cam = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    floor_d = -1.2
    gt_pt = np.array([0.4, 1.2, 3.0])
    uv = (K @ gt_pt)[:2] / (K @ gt_pt)[2]
    hit = intersect_pixels_with_floor(uv[None], K[None], up_cam, floor_d)[0]
    assert np.allclose(hit, gt_pt, atol=1e-4)


def test_floor_calibration_and_slide_aware_contacts():
    """Verify tilted floor plane recovery and 3-state (air/planted/sliding) contact classification."""
    T = 60
    fps = 30.0
    pitch = np.radians(8.0)
    up_true = np.array([0.0, -np.cos(pitch), -np.sin(pitch)], dtype=np.float64)
    x_dir = np.array([1.0, 0.0, 0.0])
    z_dir = np.cross(up_true, x_dir)
    d_true = -1.1

    l_heel = np.zeros((T, 16, 3), dtype=np.float32)
    l_fore = np.zeros((T, 16, 3), dtype=np.float32)
    r_heel = np.zeros((T, 16, 3), dtype=np.float32)
    r_fore = np.zeros((T, 16, 3), dtype=np.float32)
    kps70 = np.zeros((T, 70, 3), dtype=np.float32)

    K = estimate_K(1920, 1080)
    K_all = np.repeat(K[None], T, axis=0)
    for t in range(T):
        base = up_true * d_true + z_dir * 3.0
        lx = -0.15 + (0.8 * (t - 20) / fps if 20 <= t < 40 else (0.8 * 20 / fps if t >= 40 else 0.0))
        lz = 0.5 * (t - 20) / fps if 20 <= t < 40 else (0.5 * 20 / fps if t >= 40 else 0.0)
        lh = 0.20 if t >= 40 else 0.0
        rh = 0.20 if t >= 40 else 0.0
        lp = base + x_dir * lx + z_dir * lz + up_true * lh
        rp = base + x_dir * 0.15 + up_true * rh
        l_heel[t] = lp[None, :]
        l_fore[t] = (lp + z_dir * 0.15)[None, :]
        r_heel[t] = rp[None, :]
        r_fore[t] = (rp + z_dir * 0.15)[None, :]
        kps70[t, 13] = lp + up_true * 0.06
        kps70[t, 14] = rp + up_true * 0.06
        kps70[t, 9] = base + up_true * 0.9
        kps70[t, 10] = base + up_true * 0.9
        kps70[t, 5] = base + up_true * 1.4
        kps70[t, 6] = base + up_true * 1.4
        kps70[t, 17] = lp
        kps70[t, 15] = lp + z_dir * 0.15
        kps70[t, 16] = lp + z_dir * 0.15
        kps70[t, 20] = rp
        kps70[t, 18] = rp + z_dir * 0.15
        kps70[t, 19] = rp + z_dir * 0.15

    cal = calibrate_floor_and_gravity(
        np.concatenate([l_heel, l_fore], axis=1),
        np.concatenate([r_heel, r_fore], axis=1),
        kps70,
    )
    ang_err = np.degrees(np.arccos(np.clip(cal.up_cam @ up_true, -1, 1)))
    assert ang_err < 3.5, f"Floor normal error too high: {ang_err:.2f} deg"

    kp2d = np.zeros((T, 70, 3), dtype=np.float32)
    kp2d[:, :, :2] = project_joints_2d(kps70, K_all)
    kp2d[:, :, 2] = 0.95
    part_px = np.stack(
        [
            np.stack([kp2d[:, 17, :2], kp2d[:, 15, :2]], axis=1),
            np.stack([kp2d[:, 20, :2], kp2d[:, 18, :2]], axis=1),
        ],
        axis=1,
    )
    flow_px = np.diff(part_px, axis=0)
    flow_ok = np.ones((T - 1, 2, 2), dtype=bool)

    ca = classify_foot_contacts(
        l_heel, l_fore, r_heel, r_fore, kp2d, kps70, K_all, cal, flow_px, flow_ok, fps=fps
    )
    assert (ca.foot_state[2:17, 0] == 1).all()
    assert (ca.foot_state[23:37, 0] == 2).all()
    assert ca.foot_contact[23:37, 0].all()
    assert (ca.foot_state[23:37, 1] == 1).all()
    assert (ca.foot_state[43:58] == 0).all()
    assert ca.is_flight[43:58].all()


def test_bvh_fk_roundtrip_amass_and_results_export():
    """Verify exact BVH FK round-trip (<0.5 mm), AMASS export, resampling, and results.npz/.pt parity."""
    T = 20
    fps = 30.0
    rest = np.zeros((76, 3), dtype=np.float64)
    rest[0] = [0.0, 0.95, 0.0]
    for j in range(1, 55):
        p = SMPLX_55_PARENTS[j]
        rest[j] = rest[p] + np.array(
            [0.05 if j % 2 else -0.05, 0.08 if j in (3, 6, 9, 12, 15) else -0.08, 0.02]
        )
    rest[55:] = rest[0] + 0.1

    t_grid = np.linspace(0, 1, T)
    yaw = 0.5 * np.sin(2 * np.pi * t_grid)
    grot = np.stack([np.zeros(T), yaw, np.zeros(T)], axis=-1).astype(np.float32)
    bpose = np.zeros((T, 63), dtype=np.float32)
    bpose[:, 0] = 0.3 * np.sin(2 * np.pi * t_grid)
    bpose[:, 9] = 0.4 * np.sin(2 * np.pi * t_grid)
    transl = np.stack([0.1 * np.sin(2 * np.pi * t_grid), np.zeros(T), 0.15 * t_grid], axis=-1).astype(np.float32)
    smplx_g = {
        "global_orient": grot,
        "body_pose": bpose,
        "left_hand_pose": np.zeros((T, 45), dtype=np.float32),
        "right_hand_pose": np.zeros((T, 45), dtype=np.float32),
        "betas": np.zeros((T, 10), dtype=np.float32),
        "transl": transl,
    }

    exp_pos = np.zeros((T, 55, 3), dtype=np.float64)
    exp_rot = np.zeros((T, 55, 3, 3), dtype=np.float64)
    all_aa = np.concatenate([grot, bpose, np.zeros((T, 99), dtype=np.float32)], axis=-1).reshape(T, 55, 3)
    for t in range(T):
        exp_pos[t, 0] = rest[0] + transl[t]
        exp_rot[t, 0] = R.from_rotvec(all_aa[t, 0]).as_matrix()
        for j in range(1, 55):
            p = SMPLX_55_PARENTS[j]
            Rj = R.from_rotvec(all_aa[t, j]).as_matrix()
            exp_rot[t, j] = exp_rot[t, p] @ Rj
            exp_pos[t, j] = exp_pos[t, p] + exp_rot[t, p] @ (rest[j] - rest[p])

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        bvh_p = td / "test.bvh"
        amass_p = td / "test_amass.npz"
        save_bvh(smplx_g, fps, bvh_p, rest)
        save_amass(smplx_g, fps, amass_p, rest[0])

        bvh_names, bvh_pos = _parse_bvh_and_fk(bvh_p)
        idx_map = [bvh_names.index(n) for n in JOINT_NAMES_76[:55]]
        max_fk_err_mm = float(np.linalg.norm(bvh_pos[:, idx_map] - exp_pos, axis=-1).max()) * 1000.0
        assert max_fk_err_mm < 0.5, f"BVH FK mismatch: {max_fk_err_mm:.3f} mm"

        am = np.load(amass_p)
        assert am["poses"].shape == (T, 165)
        assert am["trans"].shape == (T, 3)
        assert am["betas"].shape == (16,)
        assert float(am["mocap_frame_rate"]) == 30.0

        res60 = resample_motion(smplx_g, 30.0, 60.0)
        assert len(res60["transl"]) == 2 * (T - 1) + 1

        # Verify results.npz & results.pt ExMR parity schema
        K = np.repeat(estimate_K(1280, 720)[None], T, axis=0)
        j76 = np.zeros((T, 76, 3), dtype=np.float32)
        j76[:, :55] = exp_pos.astype(np.float32)
        save_results(
            {
                "smpl_params_incam": smplx_g,
                "smpl_params_global": smplx_g,
                "joints_incam": j76,
                "joints_global": j76,
                "joint_names": list(JOINT_NAMES_76),
                "K_fullimg": K,
                "R_c2w": np.repeat(np.eye(3, dtype=np.float32)[None], T, axis=0),
                "t_c2w": np.zeros((T, 3), dtype=np.float32),
                "static_conf_logits": np.ones((T, 6), dtype=np.float32),
                "foot_contact": np.ones((T, 2), dtype=bool),
                "foot_state": np.ones((T, 2), dtype=np.uint8),
                "is_flight": np.zeros(T, dtype=bool),
                "fps": fps,
                "width": 1280,
                "height": 720,
                "mhr_model_params": np.zeros((T, 204), dtype=np.float32),
            },
            td,
        )
        npz = np.load(td / "results.npz", allow_pickle=True)
        for req_key in (
            "smpl_params_global_global_orient",
            "smpl_params_global_body_pose",
            "smpl_params_global_transl",
            "joints_global",
            "joints_incam",
            "joint_names",
            "K_fullimg",
            "R_c2w",
            "t_c2w",
            "foot_contact",
            "foot_state",
            "mhr_model_params",
        ):
            assert req_key in npz
        assert len(npz["joint_names"]) == 76

        pt = torch.load(td / "results.pt", map_location="cpu", weights_only=False)
        assert "smpl_params_global" in pt and "smpl_params_incam" in pt
        assert pt["joints_global"].shape == (T, 76, 3)


def test_world_transform_gravity_alignment_and_upright_frame():
    """Verify world transform aligns floor normal strictly to +Y and places soles at Y = 0."""
    T = 15
    pitch = np.radians(7.0)
    up_cam = np.array([0.0, -np.cos(pitch), -np.sin(pitch)], dtype=np.float32)
    base = np.array([0.0, 0.2, 4.0], dtype=np.float32)
    jc_cam = np.zeros((T, 127, 3), dtype=np.float32)
    jc_cam[:, 1] = base
    jc_cam[:, 2] = base + np.array([0.1, 0.0, 0.0])
    jc_cam[:, 18] = base + np.array([-0.1, 0.0, 0.0])
    jc_cam[:, 75] = base + up_cam * 0.5 + np.array([0.2, 0.0, 0.0])
    jc_cam[:, 39] = base + up_cam * 0.5 + np.array([-0.2, 0.0, 0.0])
    jc_cam[:, 3] = base - up_cam * 0.4 + np.array([0.1, 0.0, 0.0])
    jc_cam[:, 19] = base - up_cam * 0.4 + np.array([-0.1, 0.0, 0.0])
    jc_cam[:, 4] = base - up_cam * 0.8 + np.array([0.1, 0.0, 0.0])
    jc_cam[:, 20] = base - up_cam * 0.8 + np.array([-0.1, 0.0, 0.0])
    verts = np.zeros((T, 20, 3), dtype=np.float32)
    verts[:, :10] = (base - up_cam * 0.85)[None, None, :]
    verts[:, 10:] = (base - up_cam * 0.85)[None, None, :]
    floor_d = float((base - up_cam * 0.85) @ up_cam)
    cal = FloorCalibration(up_cam=up_cam, floor_d=floor_d, plane_residual_m=0.0, depth_span_m=0.5)
    ca = ContactAnalysis(
        foot_contact=np.ones((T, 2), dtype=bool),
        foot_state=np.ones((T, 2), dtype=np.uint8),
        part_contact=np.ones((T, 2, 2), dtype=bool),
        part_height=np.zeros((T, 2, 2), dtype=np.float32),
        is_flight=np.zeros(T, dtype=bool),
        shoe_flow_px=np.zeros((T - 1, 2, 2, 2), dtype=np.float32),
        shoe_flow_valid=np.ones((T - 1, 2, 2), dtype=bool),
        floor_hit=np.zeros((T, 2, 3, 3), dtype=np.float32),
        floor_vel_mps=np.zeros((T - 1, 2, 2, 3), dtype=np.float32),
        static_conf_logits=np.ones((T, 6), dtype=np.float32),
    )

    wxf = compute_world_transform(
        jc_cam, verts, np.arange(10), np.arange(10, 20), cal, ca, static_cam=True
    )
    # R_c2w maps camera up_cam to exact world +Y = [0, 1, 0]
    up_w = wxf.R_c2w[0] @ up_cam
    assert np.allclose(up_w, [0.0, 1.0, 0.0], atol=1e-5)
    # Soles sit on world floor plane Y == 0
    sole_w = np.einsum("tij,tkj->tki", wxf.R_c2w, verts) + wxf.t_c2w[:, None, :]
    assert np.abs(sole_w[..., 1]).max() < 1e-4
    # Pelvis sits strictly above soles
    pel_w = np.einsum("tij,tj->ti", wxf.R_c2w, jc_cam[:, 1]) + wxf.t_c2w
    assert (pel_w[:, 1] > 0.8).all()


def test_mhr_euler_and_rot6d_conventions():
    """Verify pure-PyTorch MHR Euler helpers match scipy extrinsic 'xyz' (Rz @ Ry @ Rx) to < 1e-5."""
    rng = np.random.default_rng(7)
    eulers = rng.uniform([-1.2, -1.0, -1.5], [1.2, 1.0, 1.5], size=(25, 3)).astype(np.float32)
    Rm_scipy = R.from_euler("xyz", eulers).as_matrix().astype(np.float32)
    Rm_torch = zyx_euler_to_rotmat(torch.from_numpy(eulers)).numpy()
    assert np.abs(Rm_torch - Rm_scipy).max() < 1e-5

    e_back = rotmat_to_zyx_euler(torch.from_numpy(Rm_scipy)).numpy()
    assert np.abs(e_back - eulers).max() < 1e-5

    r6 = rotmat_to_rot6d(torch.from_numpy(Rm_scipy))
    e_6d, Rm_6d = rot6d_to_zyx_euler(r6)
    assert np.abs(Rm_6d.numpy() - Rm_scipy).max() < 1e-5
    assert np.abs(e_6d.numpy() - eulers).max() < 1e-5


def test_scene_gravity_vo_anchoring():
    """Verify gravity-anchored VO removes pitch/roll drift while preserving yaw."""
    T = 60
    t = np.linspace(0.0, 1.0, T)
    R_true = R.from_euler("y", np.radians(30.0 * t)[:, None]).as_matrix().astype(np.float32)
    R_drift = R.from_euler("xz", np.stack([np.radians(8.0 * t), np.radians(-5.0 * t)], axis=-1)).as_matrix()
    R_noisy = np.einsum("tij,tjk->tik", R_drift, R_true).astype(np.float32)

    kf_idxs = np.array([0, 15, 30, 45, 59], dtype=np.int64)
    kf_ups = np.repeat(np.array([[0.0, -1.0, 0.0]], dtype=np.float32), len(kf_idxs), axis=0)
    kf_confs = np.full(len(kf_idxs), 0.9, dtype=np.float32)

    R_fixed = anchor_rotations_to_scene_gravity(R_noisy, kf_idxs, kf_ups, kf_confs)
    up_end = R_fixed[-1] @ np.array([0.0, -1.0, 0.0])
    tilt_err_deg = float(np.degrees(np.arccos(np.clip(np.dot(up_end, [0.0, -1.0, 0.0]), -1.0, 1.0))))
    assert tilt_err_deg < 0.2, f"Gravity anchoring failed: residual tilt={tilt_err_deg:.2f} deg"

    yaw_err_deg = float(np.degrees(np.linalg.norm(R.from_matrix(R_fixed[-1] @ R_true[-1].T).as_rotvec())))
    assert yaw_err_deg < 1.0, f"Yaw distorted by gravity anchoring: {yaw_err_deg:.2f} deg"


def test_grazing_angle_contact_guard_and_moving_cam_slide_integration():
    """Verify grazing-angle planted guard and moving-camera slide-flow integration."""
    T = 30
    fps = 25.0
    K = estimate_K(3840, 2160, f_mm=39.0)
    K_all = np.repeat(K[None], T, axis=0)
    up = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    cal = FloorCalibration(up_cam=up, floor_d=-1.5, plane_residual_m=0.0, depth_span_m=0.1)

    base = np.array([0.0, 1.5, 18.0], dtype=np.float32)
    l_heel = np.broadcast_to(base + np.array([-0.15, 0.0, 0.0], np.float32), (T, 8, 3)).copy()
    l_fore = np.broadcast_to(base + np.array([-0.15, 0.0, 0.15], np.float32), (T, 8, 3)).copy()
    r_heel = np.broadcast_to(base + np.array([0.15, 0.0, 0.0], np.float32), (T, 8, 3)).copy()
    r_fore = np.broadcast_to(base + np.array([0.15, 0.0, 0.15], np.float32), (T, 8, 3)).copy()
    kps70 = np.zeros((T, 70, 3), dtype=np.float32)
    kps70[:, 17] = l_heel[:, 0]
    kps70[:, 15] = l_fore[:, 0]
    kps70[:, 16] = l_fore[:, 0]
    kps70[:, 20] = r_heel[:, 0]
    kps70[:, 18] = r_fore[:, 0]
    kps70[:, 19] = r_fore[:, 0]
    kps70[:, 9] = base + np.array([-0.1, -0.9, 0.0], np.float32)
    kps70[:, 10] = base + np.array([0.1, -0.9, 0.0], np.float32)
    kps70[:, 5] = base + np.array([-0.2, -1.4, 0.0], np.float32)
    kps70[:, 6] = base + np.array([0.2, -1.4, 0.0], np.float32)
    kps70[:, 0] = base + np.array([0.0, -1.65, 0.0], np.float32)

    kp2d = np.zeros((T, 70, 3), dtype=np.float32)
    kp2d[:, :, :2] = project_joints_2d(kps70, K_all)
    kp2d[:, :, 2] = 0.95
    jitter_y = np.where(np.arange(T) % 2 == 0, 0.6, -0.6).astype(np.float32)
    kp2d[:, 15:21, 1] += jitter_y[:, None]

    sf_px = np.full((T - 1, 2, 2, 2), np.nan, dtype=np.float32)
    sf_ok = np.zeros((T - 1, 2, 2), dtype=bool)
    ca = classify_foot_contacts(l_heel, l_fore, r_heel, r_fore, kp2d, kps70, K_all, cal, sf_px, sf_ok, fps=fps)
    assert (ca.foot_state[3:-3] == 1).all(), f"Grazing jitter falsely marked sliding: {ca.foot_state}"

    # Moving-camera slide integration: camera matches dancer slide (+1.0 m/s), so dp_cam == 0
    T2 = 31
    fps2 = 30.0
    jc_cam = np.zeros((T2, 127, 3), dtype=np.float32)
    jc_cam[:, 1] = [0.0, 0.0, 4.0]
    jc_cam[:, 2] = [0.1, 0.0, 4.0]
    jc_cam[:, 18] = [-0.1, 0.0, 4.0]
    jc_cam[:, 75] = [0.2, -0.5, 4.0]
    jc_cam[:, 39] = [-0.2, -0.5, 4.0]
    verts = np.zeros((T2, 20, 3), dtype=np.float32)
    verts[:, :10] = [0.1, 0.9, 4.0]
    verts[:, 10:] = [-0.1, 0.9, 4.0]
    cal2 = FloorCalibration(up_cam=np.array([0.0, -1.0, 0.0], np.float32), floor_d=-0.9, plane_residual_m=0.0, depth_span_m=0.0)
    fl_vel = np.zeros((T2 - 1, 2, 2, 3), dtype=np.float32)
    fl_vel[..., 0] = 1.0
    ca2 = ContactAnalysis(
        foot_contact=np.ones((T2, 2), dtype=bool),
        foot_state=np.full((T2, 2), 2, dtype=np.uint8),
        part_contact=np.ones((T2, 2, 2), dtype=bool),
        part_height=np.zeros((T2, 2, 2), dtype=np.float32),
        is_flight=np.zeros(T2, dtype=bool),
        shoe_flow_px=np.zeros((T2 - 1, 2, 2, 2), dtype=np.float32),
        shoe_flow_valid=np.ones((T2 - 1, 2, 2), dtype=bool),
        floor_hit=np.zeros((T2, 2, 3, 3), dtype=np.float32),
        floor_vel_mps=fl_vel,
        static_conf_logits=np.zeros((T2, 6), dtype=np.float32),
    )
    R_id = np.repeat(np.eye(3, dtype=np.float32)[None], T2, axis=0)
    wxf = compute_world_transform(
        jc_cam, verts, np.arange(10), np.arange(10, 20), cal2, ca2, static_cam=False, R_w2c=R_id, fps=fps2
    )
    pel_w = np.einsum("tij,tj->ti", wxf.R_c2w, jc_cam[:, 1]) + wxf.t_c2w
    travel_x = float(abs(pel_w[-1, 0] - pel_w[0, 0]))
    assert abs(travel_x - 1.0) < 0.05, f"Moving-cam slide integration failed: travel_x={travel_x:.3f}m"


def test_hand_box_flip_outlier_rejection_and_temporal_smoothing():
    """Verify hand_boxes_from_mhr70 filters Flip-TTA swaps and cross-body outliers cleanly."""
    from mhr_mocap.keypoints import hand_boxes_from_mhr70

    T = 5
    kp2d = np.zeros((T, 70, 3), dtype=np.float32)
    flip_err = np.zeros((T, 70), dtype=np.float32)

    # Place clean left hand around (1000, 800) with ~60 px span
    rng = np.random.default_rng(42)
    for t in range(T):
        kp2d[t, 62] = [1000.0, 800.0, 0.95]  # left wrist
        offsets = rng.uniform(-30.0, 30.0, size=(20, 2))
        kp2d[t, 42:62, :2] = np.array([1000.0, 760.0]) + offsets
        kp2d[t, 42:62, 2] = 0.90
        flip_err[t, 42:63] = 2.0

    # Inject a 900 px cross-body swap hallucination on frame 2 (middle tip idx 50)
    kp2d[2, 50, :2] = [120.0, 770.0]
    flip_err[2, 50] = 940.0
    # Also inject a stray cross-body outlier with low flip_err on frame 3 (pinky tip idx 58)
    kp2d[3, 58, :2] = [150.0, 790.0]
    flip_err[3, 58] = 3.0

    boxes = hand_boxes_from_mhr70(kp2d, flip_err=flip_err)
    # Every left hand box must stay tightly around x~1000 (not stretched across to x=120!)
    for t in range(T):
        x1, y1, x2, y2 = boxes[t, 0]
        assert x2 > x1 and y2 > y1
        assert x1 > 850.0 and x2 < 1150.0, f"Outlier leaked into hand box at t={t}: {boxes[t, 0]}"


def test_hand_prior_interpolation_and_stage3_hand_weights():
    """Verify invalid hand prior interpolation, cross-body weight zeroing, and MHR wrist DOF contract."""
    from mhr_mocap.optimizer import (
        WRIST_BODY_IDXS,
        _compute_hand_scales_and_weights,
        interpolate_invalid_frames,
    )

    assert WRIST_BODY_IDXS == (31, 32, 33, 41, 42, 43)

    # Linear interpolation across invalid gap [1, 2, 3] and edge hold on [0]
    arr = np.zeros((6, 4), dtype=np.float32)
    arr[1] = 10.0
    arr[4] = 40.0
    arr[2] = -999.0  # corrupt invalid frame
    arr[3] = 999.0  # corrupt invalid frame
    valid = np.array([False, True, False, False, True, False])
    interp = interpolate_invalid_frames(arr, valid)
    assert np.allclose(interp[0], 10.0)
    assert np.allclose(interp[2], 20.0)
    assert np.allclose(interp[3], 30.0)
    assert np.allclose(interp[5], 40.0)

    # Hand-scale weight gating zeroes high-flip-err swaps and cross-body outliers
    T = 4
    kp = torch.zeros((T, 70, 2), dtype=torch.float32)
    conf = torch.full((T, 70), 0.9, dtype=torch.float32)
    ferr = torch.full((T, 70), 1.5, dtype=torch.float32)
    bbox_h = torch.full((T,), 1000.0, dtype=torch.float32)
    kp[:, 62] = torch.tensor([600.0, 500.0])  # L wrist
    kp[:, 53] = torch.tensor([600.0, 450.0])  # L middle MCP (50 px -> hand_span ~ 105 px)
    kp[:, 50] = torch.tensor([600.0, 400.0])  # L middle tip (100 px)
    kp[:, 42:62] = kp[:, 53:54]  # clean cluster
    # Frame 1: massive Flip-TTA swap on idx 42 (thumb tip, local idx 0)
    ferr[1, 42] = 500.0
    # Frame 2: cross-body outlier 400 px away from wrist on idx 46 (index tip, local idx 4)
    kp[2, 46] = torch.tensor([150.0, 500.0])

    h_scales, w_lf, _, _ = _compute_hand_scales_and_weights(kp, conf, ferr, bbox_h)
    assert float(h_scales[0, 0]) > 90.0
    assert float(w_lf[0, 0]) > 0.5  # clean thumb tip has strong weight
    assert float(w_lf[1, 0]) < 1e-4  # 500 px flip swap is crushed to ~0
    assert float(w_lf[2, 4]) == 0.0  # cross-body outlier is zeroed


def test_v12_anatomical_elbow_mapping_and_skel_pivot_flag():
    """Verify extract_76_joints uses kps70[7,8] anatomical elbows by default and jcoords when use_skel_pivots=True."""
    from mhr_mocap.mapping import SMPLX55_TO_MHR_POS_NAME, extract_76_joints

    names = list(dict.fromkeys(SMPLX55_TO_MHR_POS_NAME))
    jcoords = np.zeros((3, len(names), 3), dtype=np.float32)
    kps70 = np.zeros((3, 70, 3), dtype=np.float32)
    jcoords[:, names.index("l_lowarm")] = [0.20, 1.00, 0.00]
    jcoords[:, names.index("r_lowarm")] = [-0.20, 1.00, 0.00]
    kps70[:, 7] = [0.22, 1.01, 0.01]
    kps70[:, 8] = [-0.22, 1.01, 0.01]

    j76_anat = extract_76_joints(jcoords, kps70, names, use_skel_pivots=False)
    j76_piv = extract_76_joints(jcoords, kps70, names, use_skel_pivots=True)
    assert np.allclose(j76_anat[:, 18], kps70[:, 7])
    assert np.allclose(j76_anat[:, 19], kps70[:, 8])
    assert np.allclose(j76_piv[:, 18], jcoords[:, names.index("l_lowarm")])
    assert np.allclose(j76_piv[:, 19], jcoords[:, names.index("r_lowarm")])


def test_v12_floor_plane_3d_ransac_fusion():
    """Verify 3D point-plane RANSAC recovers exact tilted floor even when surface normals have pitch bias."""
    from mhr_mocap.scene_calib import _extract_floor_normal

    H, W = 120, 160
    pitch = np.radians(6.0)
    up_true = np.array([0.0, -np.cos(pitch), -np.sin(pitch)], dtype=np.float64)
    # Construct a wide outdoor floor cloud spanning Z in [3..15 m] (span_z > 8 m -> favors 3D RANSAC!)
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    z = np.where(ys >= int(0.55 * H), 2.5 + 12.0 * (1.0 - (ys - 0.55 * H) / (0.45 * H)), 10.0)
    x = (xs - W / 2.0) / 100.0 * z
    # Plane: up_true . p = -1.5 => y = (-1.5 - up_true[2]*z) / up_true[1]
    y = (-1.5 - up_true[2] * z) / up_true[1]
    pts = np.stack([x, y, z], axis=-1).astype(np.float32)

    # Inject a +3.5 deg pitch bias into the normal head (simulating MoGe-2 outdoor grass bias)
    pitch_bad = np.radians(9.5)
    up_bad = np.array([0.0, -np.cos(pitch_bad), -np.sin(pitch_bad)], dtype=np.float32)
    nrm = np.broadcast_to(up_bad, (H, W, 3)).copy()
    mask = np.ones((H, W), dtype=bool)

    u_med_only, _ = _extract_floor_normal(nrm, mask, box=None, pts=None)
    u_fused, c_fused = _extract_floor_normal(nrm, mask, box=None, pts=pts)
    assert u_med_only is not None and u_fused is not None and c_fused > 0.5
    err_med = float(np.degrees(np.arccos(np.clip(np.dot(u_med_only, up_true), -1.0, 1.0))))
    err_fused = float(np.degrees(np.arccos(np.clip(np.dot(u_fused, up_true), -1.0, 1.0))))
    assert err_med > 3.0
    assert err_fused < 0.8, f"Expected 3D RANSAC fusion to cut biased normal error < 0.8 deg, got {err_fused:.2f}"


def test_v12_wrist_despike_and_cross_hand_swap_rejection():
    """Verify 1-2 frame wrist flip despiking and cross-hand swap + 1-frame finger teleport guards."""
    from mhr_mocap.optimizer import (
        _compute_hand_scales_and_weights,
        despike_wrist_body_pose,
    )

    T = 12
    bpose = np.zeros((T, 130), dtype=np.float32)
    t_grid = np.linspace(0.0, 1.0, T)
    bpose[:, 31] = 0.5 * t_grid  # smooth real twist
    bpose_clean = bpose.copy()
    # Inject 1-frame spike at t=3 and 2-frame Euler flip at t=7..8
    bpose[3, 31] += 2.2
    bpose[7, 41] -= 2.4
    bpose[8, 41] -= 2.3
    fixed = despike_wrist_body_pose(bpose, thresh_rad=0.65)
    assert abs(float(fixed[3, 31] - bpose_clean[3, 31])) < 0.05
    assert abs(float(fixed[7, 41])) < 0.05 and abs(float(fixed[8, 41])) < 0.05
    assert np.allclose(fixed[10:, 31], bpose_clean[10:, 31])  # smooth real motion untouched!

    # Cross-hand swap guard + 1-frame relative finger teleport spike
    kp = torch.zeros((6, 70, 2), dtype=torch.float32)
    conf = torch.full((6, 70), 0.9, dtype=torch.float32)
    ferr = torch.full((6, 70), 1.5, dtype=torch.float32)
    bbox_h = torch.full((6,), 1000.0, dtype=torch.float32)
    # Left wrist at (700, 500), Right wrist at (520, 500) -> separated by 180 px (> 0.85 * 105 px span!)
    kp[:, 62] = torch.tensor([700.0, 500.0])
    kp[:, 41] = torch.tensor([520.0, 500.0])
    kp[:, 42:62] = torch.tensor([700.0, 450.0])  # left fingers near left wrist
    kp[:, 50] = torch.tensor([700.0, 400.0])     # left middle tip -> span = 100 px
    kp[:, 21:41] = torch.tensor([520.0, 450.0])  # right fingers near right wrist
    kp[:, 29] = torch.tensor([520.0, 400.0])
    # Frame 2: left thumb tip (idx 42, local 0) swaps onto RIGHT wrist (520, 490) with LOW flip_err!
    kp[2, 42] = torch.tensor([520.0, 490.0])
    # Frame 4: left index tip (idx 46, local 4) has 1-frame 110 px teleport spike within span!
    kp[4, 46] = torch.tensor([700.0, 340.0])

    _, w_lf, _, _ = _compute_hand_scales_and_weights(kp, conf, ferr, bbox_h)
    assert float(w_lf[2, 0]) == 0.0, "Cross-hand swap must be zeroed even when flip_err is small"
    assert float(w_lf[4, 4]) < 0.05 * float(w_lf[1, 4]), "1-frame finger teleport spike must be strongly attenuated"


def test_v12_cropped_leg_visibility_guard_and_moving_cam_flight_dolly():
    """Verify cropped-leg clips skip hallucinated contacts and moving-cam flight preserves dolly velocity."""
    from mhr_mocap.ground import has_visible_feet

    T = 20
    kp_upper = np.zeros((T, 70, 3), dtype=np.float32)
    kp_upper[:, :13, 2] = 0.9  # face/torso/arms visible; feet (13..20) cropped (conf=0)
    assert not has_visible_feet(kp_upper)

    kp_full = kp_upper.copy()
    kp_full[:, 13:21, 2] = 0.85
    assert has_visible_feet(kp_full)

    # Cropped-leg classify_foot_contacts returns zero contacts & zero flight
    K = np.repeat(estimate_K(1280, 720)[None], T, axis=0)
    z3 = np.zeros((T, 8, 3), dtype=np.float32)
    k70 = np.zeros((T, 70, 3), dtype=np.float32)
    cal = calibrate_floor_and_gravity(
        z3, z3, k70, scene_up_cam=np.array([0.0, -1.0, 0.0], np.float32), scene_up_conf=0.9, feet_visible=False
    )
    assert np.allclose(cal.up_cam, [0.0, -1.0, 0.0], atol=1e-4)
    ca = classify_foot_contacts(
        z3, z3, z3, z3, kp_upper, k70, K, cal,
        np.zeros((T - 1, 2, 2, 2), np.float32), np.zeros((T - 1, 2, 2), bool), fps=30.0, feet_visible=False,
    )
    assert not ca.foot_contact.any() and not ca.is_flight.any()

    # Moving-cam dolly + airborne flight: camera moves +1.2 m/s X while dancer hops +1.2 m/s X
    # -> dp_cam == 0 during flight, so ONLY camera-dolly compensation recovers true flight travel!
    T2 = 40
    fps2 = 30.0
    v_cam_x = 1.2 / fps2  # camera moves +1.2 m/s in world +X
    # Planted on [0..15) and [25..40) (dancer world X stays fixed on planted -> cam-frame X drifts -v_cam_x!)
    # Flight on [15..25) (dancer moves +1.2 m/s X with camera -> cam-frame X stays constant!)
    jc_cam = np.zeros((T2, 127, 3), dtype=np.float32)
    cam_x = np.arange(T2, dtype=np.float32) * v_cam_x
    dancer_x = np.zeros(T2, dtype=np.float32)
    for t in range(15, 25):
        dancer_x[t] = (t - 14) * v_cam_x
    dancer_x[25:] = 10.0 * v_cam_x
    # Note: world +X maps to camera +X (subject left = +X) when R0 = diag(1, -1, -1) -> wait: check _build_initial_c2w!
    # Make R0 = diag(1, -1, -1) by placing l_hip at +X and r_hip at -X in camera frame!
    jc_cam[:, 1, 0] = dancer_x - cam_x
    jc_cam[:, 1, 2] = 4.0
    jc_cam[:, 2] = jc_cam[:, 1] + np.array([0.1, 0.0, 0.0], np.float32)
    jc_cam[:, 18] = jc_cam[:, 1] + np.array([-0.1, 0.0, 0.0], np.float32)
    jc_cam[:, 75] = jc_cam[:, 1] + np.array([0.2, -0.5, 0.0], np.float32)
    jc_cam[:, 39] = jc_cam[:, 1] + np.array([-0.2, -0.5, 0.0], np.float32)
    verts = np.zeros((T2, 20, 3), dtype=np.float32)
    verts[:, :10] = jc_cam[:, 1:2] + np.array([0.1, 0.9, 0.0], np.float32)
    verts[:, 10:] = jc_cam[:, 1:2] + np.array([-0.1, 0.9, 0.0], np.float32)

    is_fl = np.zeros(T2, dtype=bool)
    is_fl[15:25] = True
    fstate = np.where(is_fl[:, None], 0, 1).astype(np.uint8)
    ca_mv = ContactAnalysis(
        foot_contact=np.repeat((~is_fl)[:, None], 2, axis=1),
        foot_state=np.repeat(fstate, 2, axis=1),
        part_contact=np.broadcast_to((~is_fl)[:, None, None], (T2, 2, 2)).copy(),
        part_height=np.zeros((T2, 2, 2), dtype=np.float32),
        is_flight=is_fl,
        shoe_flow_px=np.zeros((T2 - 1, 2, 2, 2), dtype=np.float32),
        shoe_flow_valid=np.ones((T2 - 1, 2, 2), dtype=bool),
        floor_hit=np.zeros((T2, 2, 3, 3), dtype=np.float32),
        floor_vel_mps=np.zeros((T2 - 1, 2, 2, 3), dtype=np.float32),
        static_conf_logits=np.zeros((T2, 6), dtype=np.float32),
    )
    cal_mv = FloorCalibration(up_cam=np.array([0.0, -1.0, 0.0], np.float32), floor_d=-0.9, plane_residual_m=0.0, depth_span_m=0.0)
    R_id = np.repeat(np.eye(3, dtype=np.float32)[None], T2, axis=0)
    wxf = compute_world_transform(
        jc_cam, verts, np.arange(10), np.arange(10, 20), cal_mv, ca_mv, static_cam=False, R_w2c=R_id, fps=fps2
    )
    pel_w = np.einsum("tij,tj->ti", wxf.R_c2w, jc_cam[:, 1]) + wxf.t_c2w
    # Expected total X travel = 10 * v_cam_x = 0.40 m (without v_cam_est it would be ~0.0 m!)
    travel_x = float(abs(pel_w[-1, 0] - pel_w[0, 0]))
    assert travel_x > 0.30, f"Moving-cam flight dolly compensation failed: travel_x={travel_x:.3f}m (expected ~0.40m)"


def test_v12_preserve_cublas_workspace_guard(monkeypatch):
    """Verify tracker's _preserve_cublas_workspace restores CUBLAS_WORKSPACE_CONFIG after mutation."""
    import os

    from mhr_mocap.tracker import _preserve_cublas_workspace

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with _preserve_cublas_workspace():
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with _preserve_cublas_workspace():
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"



