"""GPU Differentiable Whole-Sequence Spatio-Temporal MHR Bundle Adjustment.

Jointly optimizes:
- Single shared identity shape (45) and skeleton scale (28) across the entire sequence
- Per-frame root translation (3), continuous 6D root rotation (6), body pose (130), hand pose (108)

Two-stage optimization:
- Stage A (Kinematics & Identity Lock): Robust 70-keypoint 2D reprojection (Sapiens2-1B + Flip-TTA)
  + SAM 3D Body 3D prior + MHR anatomical limits + high-order Huber temporal smoothness.
- Floor & Slide-Aware Contact Re-calibration on the clean Stage-A sole mesh.
- Stage B (Physics & Ground Refinement): Adds zero floor penetration on all 974 foot sole vertices,
  heel/forefoot-specific floor grounding, floor-ray depth anchoring (~7mm/px depth precision),
  planted zero-skating, sliding optical-flow velocity matching, and ballistic flight gravity prior.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from mhr_mocap.assets import gpu_vram_gb
from mhr_mocap.ground import (
    ContactAnalysis,
    FloorCalibration,
    calibrate_floor_and_gravity,
    calibrate_shared_floor_and_gravity,
    classify_foot_contacts,
    has_visible_feet,
)
from mhr_mocap.mhr_model import MHRBodyModel, rot6d_to_zyx_euler, rotmat_to_rot6d, zyx_euler_to_rotmat

log = logging.getLogger("mhr_mocap.optimizer")


@dataclass
class OptimizerConfig:
    iters_stage1: int = 110
    iters_stage2: int = 130
    iters_stage3: int = 80  # Dedicated Stage-C hand & wrist polish (body/legs/feet 100% frozen)
    chunk_size: int = 512  # sequences longer than this use overlapping windows
    chunk_overlap: int = 32
    static_cam: bool = True
    # Key loss weights (physically balanced across dimensionless GMOF 2D and metric m^2 3D/ground terms!)
    w_reproj: float = 1800.0
    # Anisotropic root-relative 3D prior: moderate in image plane (X, Y) so Sapiens2-1B sharpens 2D alignment,
    # strong along unobservable monocular depth Z (5x) to prevent out-of-plane limb buckling!
    w_prior_3d: float = 1200.0
    w_prior_3d_z_mult: float = 5.0
    w_prior_pose: float = 40.0
    w_prior_hand: float = 20.0
    w_prior_shape: float = 10.0
    w_prior_scale: float = 35.0
    w_limits: float = 25.0
    # Anisotropic temporal smoothness: light in 2D image plane, strong along weakly-observable camera depth Z!
    w_acc_3d: float = 1400.0
    w_acc_3d_z_mult: float = 4.5
    w_vel_3d_z: float = 320.0
    w_jerk_3d: float = 550.0
    w_acc_pose: float = 55.0
    w_acc_hand: float = 24.0
    w_acc_grot: float = 110.0
    w_vel_z: float = 1600.0
    w_acc_camt: float = 2400.0
    w_jerk_camt_z: float = 0.0
    # Stage-2 floor & slide-aware contact physics (scaled properly in m^2 to lock depth Z without hurting 2D!)
    w_floor_pen: float = 4500.0
    w_soft_ground: float = 24.0  # Geman-McClure soft floor pull (fixes depth drift, preserves hops!)
    w_contact_height: float = 4200.0
    w_floor_ray: float = 2200.0
    w_planted_skate: float = 18000.0
    w_seg_pin: float = 2000.0  # Contiguous planted-segment centroid pinning (eigenvalue-1.0 zero slow drift!)
    w_slide_flow: float = 1200.0
    w_flight_gravity: float = 250.0
    w_flight_horiz: float = 1200.0  # Newton's 1st Law horizontal ballistic inertia in flight!
    # Stage-3 dedicated hand & wrist optimization (physically balanced across dimensionless 2D GMOF & metric m^2 3D terms!)
    w_hand_2d_abs: float = 800.0
    w_hand_2d_rel: float = 900.0
    w_hand_2d_bone: float = 650.0
    w_hand_3d: float = 12000.0
    w_hand_3d_z_mult: float = 3.5
    w_hand_acc_3d: float = 115000.0
    w_hand_jerk_3d: float = 140000.0
    w_hand_vel_z: float = 9000.0
    w_hand_acc_wrist: float = 260.0
    w_hand_acc_param: float = 140.0
    # Denoising sigma (seconds) applied ONLY to the raw per-frame SAM 3D Body PRIOR targets (never blurs 2D!)
    prior_denoise_s: float = 0.055
    # Separate matched zero-phase polish: incam stays crisp (~0.5 frame) for sharp 2D alignment,
    # global gets smooth (~1.35 frame) matched FK polish; because grot6d is already optimizer-smoothed,
    # camera-world gravity spread stays < 0.5 deg (3-5x tighter than ExMR)!
    smooth_incam_s: float = 0.016
    smooth_global_s: float = 0.045


# MHR body_pose indices for forearm pronation/supination twist + 2-DOF wrist flexion/deviation:
# Right: [31=r_lowarm_twist, 32=r_wrist_ry, 33=r_wrist_rz]
# Left : [41=l_lowarm_twist, 42=l_wrist_ry, 43=l_wrist_rz]
WRIST_BODY_IDXS: tuple[int, ...] = (31, 32, 33, 41, 42, 43)

# MHR-70 finger indices & 20 adjacent bone (parent, child) pairs per side
_L_WRIST_IDX = 62
_R_WRIST_IDX = 41
_L_FINGER_IDXS = tuple(range(42, 62))
_R_FINGER_IDXS = tuple(range(21, 41))
_L_HAND_BONES: tuple[tuple[int, int], ...] = (
    (62, 45), (45, 44), (44, 43), (43, 42),  # left thumb
    (62, 49), (49, 48), (48, 47), (47, 46),  # left index
    (62, 53), (53, 52), (52, 51), (51, 50),  # left middle
    (62, 57), (57, 56), (56, 55), (55, 54),  # left ring
    (62, 61), (61, 60), (60, 59), (59, 58),  # left pinky
)
_R_HAND_BONES: tuple[tuple[int, int], ...] = (
    (41, 24), (24, 23), (23, 22), (22, 21),  # right thumb
    (41, 28), (28, 27), (27, 26), (26, 25),  # right index
    (41, 32), (32, 31), (31, 30), (30, 29),  # right middle
    (41, 36), (36, 35), (35, 34), (34, 33),  # right ring
    (41, 40), (40, 39), (39, 38), (38, 37),  # right pinky
)
# Per-finger role emphasis across local index 0..19 (0,4,8,12,16 are tips; 3,7,11,15,19 are MCP knuckles)
_FINGER_ROLE_20 = tuple(
    1.35 if (i % 4 == 0) else (1.15 if (i % 4 == 3) else 1.0) for i in range(20)
)


def interpolate_invalid_frames(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linearly interpolate invalid frames along axis 0 from nearest valid frames (holding endpoints)."""
    out = np.asarray(arr, dtype=np.float32).copy()
    mask = np.asarray(valid, dtype=bool).reshape(-1)
    T = len(out)
    if T <= 1 or mask.all() or not mask.any():
        return out
    t_all = np.arange(T, dtype=np.float64)
    t_ok = t_all[mask]
    flat = out.reshape(T, -1)
    for c in range(flat.shape[1]):
        flat[:, c] = np.interp(t_all, t_ok, flat[mask, c])
    return flat.reshape(out.shape)


def despike_wrist_body_pose(bpose: np.ndarray, thresh_rad: float = 0.65) -> np.ndarray:
    """Despike isolated 1-2 frame forearm-twist / wrist Euler flips from SAM 3D Body hand fusion."""
    out = np.asarray(bpose, dtype=np.float32).copy()
    T = len(out)
    if T < 5:
        return out
    for col in WRIST_BODY_IDXS:
        x = out[:, col].copy()
        for t in range(1, T - 1):
            nb = 0.5 * (x[t - 1] + x[t + 1])
            if abs(x[t] - nb) > thresh_rad and abs(x[t + 1] - x[t - 1]) < thresh_rad:
                x[t] = nb
        for t in range(1, T - 2):
            nb0, nb1 = x[t - 1], x[t + 2]
            if abs(nb1 - nb0) < thresh_rad:
                mid = 0.5 * (nb0 + nb1)
                if abs(x[t] - mid) > thresh_rad and abs(x[t + 1] - mid) > thresh_rad:
                    x[t] = (2.0 * nb0 + nb1) / 3.0
                    x[t + 1] = (nb0 + 2.0 * nb1) / 3.0
        out[:, col] = x
    return out


def _compute_hand_scales_and_weights(
    kp2d_tgt: torch.Tensor,
    kp2d_conf: torch.Tensor,
    flip_err: torch.Tensor,
    bbox_h: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-hand pixel scales (T, 2) and Flip-TTA + swap/spike-gated finger weights (T, 20) per side."""
    dev = kp2d_tgt.device
    T = kp2d_tgt.shape[0]
    role20 = torch.tensor(_FINGER_ROLE_20, device=dev, dtype=torch.float32)

    hand_scales = []
    finger_weights = []
    wrist_ok_list = []
    for f_idxs, w_idx, opp_w_idx, mcp_idx, tip_idx in (
        (_L_FINGER_IDXS, _L_WRIST_IDX, _R_WRIST_IDX, 53, 50),  # left hand: middle MCP=53, middle tip=50
        (_R_FINGER_IDXS, _R_WRIST_IDX, _L_WRIST_IDX, 32, 29),  # right hand: middle MCP=32, middle tip=29
    ):
        w_xy = kp2d_tgt[:, w_idx]  # (T, 2)
        w_c = kp2d_conf[:, w_idx]
        w_fe = flip_err[:, w_idx]
        opp_xy = kp2d_tgt[:, opp_w_idx]
        opp_c = kp2d_conf[:, opp_w_idx]
        f_xy = kp2d_tgt[:, list(f_idxs)]  # (T, 20, 2)
        f_c = kp2d_conf[:, list(f_idxs)]
        f_fe = flip_err[:, list(f_idxs)]

        # Estimate hand pixel span robustly even when fingers curl into a fist
        d_mcp = (kp2d_tgt[:, mcp_idx] - w_xy).norm(dim=-1) * 2.1
        d_tip = (kp2d_tgt[:, tip_idx] - w_xy).norm(dim=-1)
        raw_span = torch.maximum(d_mcp, d_tip)
        fallback = (0.11 * bbox_h).clamp(min=36.0)
        good_span = (w_c > 0.30) & (kp2d_conf[:, mcp_idx] > 0.30) & (w_fe < 25.0) & (flip_err[:, mcp_idx] < 25.0)
        span = torch.where(good_span, raw_span, fallback).clamp(min=36.0)
        if good_span.sum() >= 3:
            med_span = span[good_span].median()
            span = span.clamp(min=float(med_span * 0.65), max=float(med_span * 1.65))

        sig_flip = (0.20 * span).clamp(min=6.0)
        w_agree = torch.exp(-((w_fe / sig_flip) ** 2))
        w_valid = torch.where(w_c > 0.25, w_c.clamp(0.0, 1.0), torch.zeros_like(w_c)) * w_agree

        f_base = torch.where(f_c > 0.28, f_c.clamp(0.0, 1.0).square(), torch.zeros_like(f_c))
        f_agree = torch.exp(-((f_fe / sig_flip[:, None]) ** 2))

        # 1. Soft anatomical span guard: smoothly attenuate fingers > 1.45x span, zero > 1.85x span
        f_dist = (f_xy - w_xy[:, None, :]).norm(dim=-1)
        excess = F.relu(f_dist / span[:, None] - 1.45)
        f_near = torch.where(
            (w_valid > 0.15)[:, None],
            torch.where(f_dist < (1.85 * span[:, None]), torch.exp(-((excess / 0.28) ** 2)), torch.zeros_like(f_dist)),
            torch.ones_like(f_dist),
        )

        # 2. Cross-hand swap guard: when both wrists are confident and separated (> 0.85 * span),
        #    reject finger detections that jumped onto the OPPOSITE hand!
        wrist_sep = (w_xy - opp_xy).norm(dim=-1)
        opp_dist = (f_xy - opp_xy[:, None, :]).norm(dim=-1)
        can_swap = (w_valid > 0.20) & (opp_c > 0.30) & (wrist_sep > 0.85 * span)
        swapped = can_swap[:, None] & (opp_dist < 0.80 * f_dist) & (f_dist > 0.75 * span[:, None])
        f_not_swapped = torch.where(swapped, torch.zeros_like(f_dist), torch.ones_like(f_dist))

        # 3. 1-frame wrist-relative 2D teleport spike attenuation (only when both neighbors are observed!)
        f_temp_ok = torch.ones_like(f_dist)
        if T >= 3:
            f_rel = f_xy - w_xy[:, None, :]
            mid_pred = 0.5 * (f_rel[:-2] + f_rel[2:])
            spike = (f_rel[1:-1] - mid_pred).norm(dim=-1) / span[1:-1, None]
            nb_valid = (
                (f_c[:-2] > 0.28)
                & (f_c[2:] > 0.28)
                & (w_valid[:-2, None] > 0.15)
                & (w_valid[2:, None] > 0.15)
            )
            f_temp_ok[1:-1] = torch.where(
                nb_valid,
                torch.exp(-(F.relu(spike - 0.42) / 0.25).square()),
                torch.ones_like(spike),
            )

        fw = f_base * f_agree * f_near * f_not_swapped * f_temp_ok * w_valid[:, None] * role20[None, :]
        hand_scales.append(span)
        finger_weights.append(fw)
        wrist_ok_list.append(w_valid)

    return (
        torch.stack(hand_scales, dim=1),  # (T, 2)
        finger_weights[0],  # (T, 20) left
        finger_weights[1],  # (T, 20) right
        torch.stack(wrist_ok_list, dim=1),  # (T, 2)
    )


def _gmof(res: torch.Tensor, sigma: float) -> torch.Tensor:
    """Geman-McClure robust loss over the last dimension."""
    r2 = res.square().sum(dim=-1)
    return r2 / (r2 + sigma * sigma)


def _keypoint_weights(
    kp2d_conf: torch.Tensor,
    flip_err: torch.Tensor,
    bbox_h: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Per-frame, per-keypoint 2D weights combining detector score, Flip-TTA certainty, and anatomical role."""
    # Zero out low-confidence detections
    base = torch.where(kp2d_conf > 0.25, kp2d_conf.clamp(0.0, 1.0), torch.zeros_like(kp2d_conf))
    # Epistemic Flip-TTA downweighting: ambiguous/occluded joints have high flip disagreement
    sigma_flip = (0.035 * bbox_h).clamp(min=8.0)[:, None]
    agree = torch.exp(-((flip_err / sigma_flip) ** 2))
    w = base * agree

    # Anatomical role weights across MHR-70:
    # 0..4: face; 5..12: shoulders/elbows/hips/knees; 13..20: ankles+heels+toes;
    # 21..40: right fingers; 41: right wrist; 42..61: left fingers; 62: left wrist;
    # 63..69: olecranon, cubital fossa, acromion, neck
    role = torch.ones(70, device=device, dtype=torch.float32)
    role[0:5] = 0.55  # face
    role[5:9] = 1.25  # shoulders + elbows
    # Sapiens2's 2D hip landmarks sit ~4-13 px higher (external waistband/iliac crest) than MHR's
    # internal femoral-head joint (`l_upleg`/`r_upleg`); softer hip weight prevents pulling the
    # pelvis upward relative to ankles and depth Z while keeping distant-person hip alignment stable.
    role[9:11] = 0.40  # hips
    role[11:13] = 1.25  # knees
    role[13:15] = 2.0  # ankles
    role[15:21] = 2.4  # big/small toes + heels (critical for foot articulation!)
    role[[41, 62]] = 2.4  # wrists (sharper wrist alignment for both arms and hands)
    role[21:41] = 0.45  # right fingers
    role[42:62] = 0.45  # left fingers
    role[63:69] = 0.70  # anatomical elbow/shoulder surface landmarks (extra twist cues!)
    role[69] = 0.85  # neck
    return w * role[None, :]


def _optimize_window(
    mhr_model: MHRBodyModel,
    sam_init: dict[str, np.ndarray],
    kp2d_mhr70: np.ndarray,
    flip_err: np.ndarray,
    boxes: np.ndarray,
    K_fullimg: np.ndarray,
    fps: float,
    cfg: OptimizerConfig,
    R_w2c: np.ndarray | None,
    visual_roll_rad: float | None,
    visual_roll_conf: float,
    shoe_flow_px: np.ndarray,
    shoe_flow_valid: np.ndarray,
    shared_shape_init: np.ndarray | None = None,
    shared_scale_init: np.ndarray | None = None,
    freeze_identity: bool = False,
    scene_up_cam: np.ndarray | None = None,
    scene_up_conf: float = 0.0,
    valid_mask: np.ndarray | None = None,
    occ_weight: np.ndarray | None = None,
    fixed_floor_cal: FloorCalibration | None = None,
    warm_start: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], FloorCalibration, ContactAnalysis]:
    """Optimize one contiguous temporal window on GPU."""
    dev = mhr_model.scale_mean.device
    T = len(kp2d_mhr70)
    v_mask_np = np.ones(T, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    has_sparse = not bool(v_mask_np.all())
    vm_t = torch.from_numpy(v_mask_np.astype(np.float32)).to(dev)  # (T,)
    vm_idx = v_mask_np if v_mask_np.any() else np.ones(T, dtype=bool)

    # Shared single-identity shape & scale (robust median across valid frames)
    if warm_start is not None and "shape" in warm_start and "scale" in warm_start:
        sh0 = np.asarray(warm_start["shape"], dtype=np.float32).reshape(1, -1)
        sc0 = np.asarray(warm_start["scale"], dtype=np.float32).reshape(1, -1)
    else:
        sh0 = shared_shape_init if shared_shape_init is not None else np.median(sam_init["shape"][vm_idx], axis=0, keepdims=True)
        sc0 = shared_scale_init if shared_scale_init is not None else np.median(sam_init["scale"][vm_idx], axis=0, keepdims=True)
    shape_init = torch.from_numpy(sh0.astype(np.float32)).to(dev)
    scale_init = torch.from_numpy(sc0.astype(np.float32)).to(dev)

    grot_src = warm_start["global_rot"] if (warm_start is not None and "global_rot" in warm_start) else sam_init["global_rot"]
    grot_euler_init = torch.from_numpy(grot_src.astype(np.float32)).to(dev)
    grot_mat_init = zyx_euler_to_rotmat(grot_euler_init)
    grot6d_init = rotmat_to_rot6d(grot_mat_init)
    bpose_np = despike_wrist_body_pose(sam_init["body_pose"].astype(np.float32))
    bpose_warm = warm_start["body_pose"].astype(np.float32) if (warm_start is not None and "body_pose" in warm_start) else bpose_np
    bpose_init = torch.from_numpy(bpose_warm).to(dev)
    hand_raw_np = sam_init["hand"].astype(np.float32)
    hand_valid_np = (
        np.asarray(sam_init["hand_valid"], dtype=bool)
        if "hand_valid" in sam_init
        else np.ones((T, 2), dtype=bool)
    )
    if has_sparse:
        hand_valid_np = hand_valid_np & v_mask_np[:, None]
    # Validity-interpolated hand initialization & priors: invalid/blurry body-only frames
    # are smoothly bridged from valid high-res hand-decoder frames rather than polluting them!
    hand_clean_np = hand_raw_np.copy()
    hand_clean_np[:, :54] = interpolate_invalid_frames(hand_raw_np[:, :54], hand_valid_np[:, 0])
    hand_clean_np[:, 54:] = interpolate_invalid_frames(hand_raw_np[:, 54:], hand_valid_np[:, 1])
    hand_warm = warm_start["hand"].astype(np.float32) if (warm_start is not None and "hand" in warm_start) else hand_clean_np
    hand_init = torch.from_numpy(hand_warm).to(dev)
    hand_valid_w = torch.from_numpy(np.where(hand_valid_np, 1.0, 0.15).astype(np.float32)).to(dev)  # (T, 2)
    if warm_start is not None and "cam_t" in warm_start:
        camt_raw_np = warm_start["cam_t"].astype(np.float32).copy()
    else:
        camt_raw_np = sam_init["pred_cam_t"].astype(np.float32).copy()
        if cfg.prior_denoise_s > 0.0 and T >= 5:
            from scipy.ndimage import gaussian_filter1d

            # Gently pre-denoise raw SAM 3D Body depth Z spikes (~1.6 frames) so Adam starts cleanly
            # without distorting real sprints or jumps!
            camt_raw_np[:, 2] = gaussian_filter1d(camt_raw_np[:, 2], sigma=cfg.prior_denoise_s * fps, axis=0, mode="nearest")
    camt_init = torch.from_numpy(camt_raw_np).to(dev)
    z_med = float(np.median(camt_raw_np[vm_idx, 2])) if T > 0 else 4.0
    # Perspective step scaling: depth error scales linearly with camera distance Z (~16-20m outdoors)
    z_lr_scale = float(np.clip(z_med / 4.5, 1.0, 4.0))
    feet_visible = has_visible_feet(kp2d_mhr70, valid_mask=v_mask_np if has_sparse else None)

    # Root-relative 3D keypoint & pose prior from SAM 3D Body.
    # CRITICAL: Denoise the raw single-frame SAM 3D Body prior over time (sigma ~ 1.6 frames)
    # so the prior anchors out-of-plane 3D depth cleanly WITHOUT injecting 50 m/s^2 per-frame depth jitter!
    k3d_raw = sam_init["pred_keypoints_3d"].astype(np.float32)
    k3d_rel_np = k3d_raw - 0.5 * (k3d_raw[:, 9:10] + k3d_raw[:, 10:11])
    # Wrist-relative 3D finger priors (interpolated across invalid hand frames before denoising!)
    k3d_lf_rel_np = interpolate_invalid_frames(
        k3d_raw[:, list(_L_FINGER_IDXS)] - k3d_raw[:, _L_WRIST_IDX : _L_WRIST_IDX + 1], hand_valid_np[:, 0]
    )
    k3d_rf_rel_np = interpolate_invalid_frames(
        k3d_raw[:, list(_R_FINGER_IDXS)] - k3d_raw[:, _R_WRIST_IDX : _R_WRIST_IDX + 1], hand_valid_np[:, 1]
    )
    hand_np = hand_clean_np
    if cfg.prior_denoise_s > 0.0 and T >= 5:
        from scipy.ndimage import gaussian_filter1d

        psig = cfg.prior_denoise_s * fps
        k3d_rel_prior_np = k3d_rel_np.copy()
        k3d_rel_prior_np[..., :2] = gaussian_filter1d(k3d_rel_np[..., :2], sigma=psig * 0.65, axis=0, mode="nearest")
        k3d_rel_prior_np[..., 2] = gaussian_filter1d(k3d_rel_np[..., 2], sigma=psig * 1.4, axis=0, mode="nearest")
        k3d_lf_rel_np = gaussian_filter1d(k3d_lf_rel_np, sigma=psig * 0.85, axis=0, mode="nearest")
        k3d_rf_rel_np = gaussian_filter1d(k3d_rf_rel_np, sigma=psig * 0.85, axis=0, mode="nearest")
        bpose_prior_np = gaussian_filter1d(bpose_np, sigma=psig, axis=0, mode="nearest")
        hand_prior_np = gaussian_filter1d(hand_np, sigma=psig * 0.85, axis=0, mode="nearest")
    else:
        k3d_rel_prior_np, bpose_prior_np, hand_prior_np = k3d_rel_np, bpose_np, hand_np

    k3d_prior_rel = torch.from_numpy(k3d_rel_prior_np.astype(np.float32)).to(dev)
    k3d_lf_prior = torch.from_numpy(k3d_lf_rel_np.astype(np.float32)).to(dev)  # (T, 20, 3)
    k3d_rf_prior = torch.from_numpy(k3d_rf_rel_np.astype(np.float32)).to(dev)  # (T, 20, 3)
    bpose_rot_prior = torch.from_numpy(bpose_prior_np[:, :124].astype(np.float32)).to(dev)
    hand_prior = torch.from_numpy(hand_prior_np.astype(np.float32)).to(dev)

    # 2D targets & weights
    kp2d_tgt = torch.from_numpy(kp2d_mhr70[:, :, :2].astype(np.float32)).to(dev)
    kp2d_conf = torch.from_numpy(kp2d_mhr70[:, :, 2].astype(np.float32)).to(dev)
    flip_err_t = torch.from_numpy(flip_err.astype(np.float32)).to(dev)
    bbox_h = torch.from_numpy((boxes[:, 3] - boxes[:, 1]).astype(np.float32)).to(dev).clamp(min=32.0)
    w2d = _keypoint_weights(kp2d_conf, flip_err_t, bbox_h, dev)
    hand_scales_t, w_lf20, w_rf20, _ = _compute_hand_scales_and_weights(kp2d_tgt, kp2d_conf, flip_err_t, bbox_h)
    if occ_weight is not None:
        occ_t = torch.from_numpy(np.asarray(occ_weight, dtype=np.float32)).to(dev)
        w2d = w2d * occ_t
        w_lf20 = w_lf20 * occ_t[:, list(_L_FINGER_IDXS)]
        w_rf20 = w_rf20 * occ_t[:, list(_R_FINGER_IDXS)]
    if has_sparse:
        w2d = w2d * vm_t[:, None]
        w_lf20 = w_lf20 * vm_t[:, None]
        w_rf20 = w_rf20 * vm_t[:, None]

    # Scale prior weights: slightly softer on hand scales (indices 8=r_hands, 9=l_hands) so Stage A fits palm size
    scale_prior_w = torch.ones((1, scale_init.shape[1]), device=dev, dtype=torch.float32)
    scale_prior_w[:, [8, 9]] = 0.35

    # Adaptive inversion reliability guard: on strongly inverted/upside-down poses (e.g. breakdance freezes),
    # 2D pose detectors occasionally swap left/right limbs; smoothly attenuate w2d (0.40x..1.0x) so
    # SAM 3D Body's DINOv3 3D head cleanly prevents left/right limb flips while keeping 1.0x on upright poses!
    sh_p = 0.5 * (k3d_prior_rel[:, 5] + k3d_prior_rel[:, 6])
    hp_p = 0.5 * (k3d_prior_rel[:, 9] + k3d_prior_rel[:, 10])
    tu_p = F.normalize(sh_p - hp_p, dim=-1, eps=1e-6)
    upright_rel = ((-tu_p[:, 1] - 0.10) / 0.45).clamp(0.0, 1.0)
    inv_scale = 0.40 + 0.60 * upright_rel
    w2d = w2d * inv_scale[:, None]

    K_t = torch.from_numpy(K_fullimg.astype(np.float32)).to(dev)
    fx = K_t[:, 0, 0:1]
    fy = K_t[:, 1, 1:2]
    cx = K_t[:, 0, 2:3]
    cy = K_t[:, 1, 2:3]

    # Trainable tensors:
    # CRITICAL: MHR body_pose[:, 124:130] are 1-DOF translational bone-offset params!
    # Lock them to a SINGLE shared constant across all frames so bone lengths never stretch!
    shape_opt = shape_init.clone().requires_grad_(not freeze_identity)
    scale_opt = scale_init.clone().requires_grad_(not freeze_identity)
    grot6d_opt = grot6d_init.clone().requires_grad_(True)
    bpose_rot_init = bpose_init[:, :124].clone()
    bpose_trans_init = torch.median(bpose_init[vm_idx, 124:130], dim=0, keepdim=True).values
    bpose_rot_opt = bpose_rot_init.clone().requires_grad_(True)
    bpose_trans_opt = bpose_trans_init.clone().requires_grad_(not freeze_identity)
    hand_opt = hand_init.clone().requires_grad_(True)
    camt_opt = camt_init.clone().requires_grad_(True)

    # Scale time-derivative weights for frame rates other than 30 fps
    dt_scale = (fps / 30.0) ** 2

    def full_bpose() -> torch.Tensor:
        return torch.cat([bpose_rot_opt, bpose_trans_opt.expand(T, -1)], dim=1)

    def eval_seq(need_verts: bool = False):
        g_euler, g_mat = rot6d_to_zyx_euler(grot6d_opt)
        out = mhr_model(
            g_euler,
            full_bpose(),
            hand_opt,
            scale_opt,
            shape_opt,
            cam_t=camt_opt,
            apply_correctives=False,
            camera_frame=True,
            return_verts=need_verts,
            return_jrots=False,
        )
        k70_cam = out["kps70"]
        z_safe = k70_cam[..., 2].clamp(min=0.25)
        u = fx * k70_cam[..., 0] / z_safe + cx
        v = fy * k70_cam[..., 1] / z_safe + cy
        k2d = torch.stack([u, v], dim=-1)
        return out, k2d, g_mat

    def base_losses(out: dict[str, torch.Tensor], k2d: torch.Tensor) -> torch.Tensor:
        k70_cam = out["kps70"]
        # 1. Robust 2D reprojection loss on ALL 70 MHR keypoints
        r2d = (k2d - kp2d_tgt) / bbox_h[:, None, None]
        l_2d = (w2d * _gmof(r2d, 0.055)).mean() * cfg.w_reproj

        # 2. Anisotropic root-relative 3D prior to SAM 3D Body:
        #    light/moderate in image plane (X, Y) so Sapiens2 2D sharpens limbs/feet,
        #    5x stronger along unobservable camera depth Z so limbs never buckle out-of-plane!
        k70_rel = k70_cam - 0.5 * (k70_cam[:, 9:10] + k70_cam[:, 10:11])
        l_3d_xy = (
            F.huber_loss(k70_rel[:, :21, :2], k3d_prior_rel[:, :21, :2], delta=0.05)
            + 0.18 * F.huber_loss(k70_rel[:, [41, 62], :2], k3d_prior_rel[:, [41, 62], :2], delta=0.05)
        )
        l_3d_z = (
            F.huber_loss(k70_rel[:, :21, 2], k3d_prior_rel[:, :21, 2], delta=0.04)
            + 0.5 * F.huber_loss(k70_rel[:, [41, 62], 2], k3d_prior_rel[:, [41, 62], 2], delta=0.04)
        ) * cfg.w_prior_3d_z_mult
        l_3d = (l_3d_xy + l_3d_z) * cfg.w_prior_3d

        # 3. Pose, hand (validity-weighted per side), shape, scale priors & anatomical limits
        l_pose = F.huber_loss(bpose_rot_opt, bpose_rot_prior, delta=0.35) * cfg.w_prior_pose
        l_pose = l_pose + (bpose_trans_opt - bpose_trans_init).square().mean() * 250.0
        l_hand_l = (
            hand_valid_w[:, 0:1] * F.huber_loss(hand_opt[:, :54], hand_prior[:, :54], delta=0.35, reduction="none")
        ).mean()
        l_hand_r = (
            hand_valid_w[:, 1:2] * F.huber_loss(hand_opt[:, 54:], hand_prior[:, 54:], delta=0.35, reduction="none")
        ).mean()
        l_hand = 0.5 * (l_hand_l + l_hand_r) * cfg.w_prior_hand
        l_id = (
            (shape_opt - shape_init).square().mean() * cfg.w_prior_shape
            + (scale_prior_w * (scale_opt - scale_init).square()).mean() * cfg.w_prior_scale
        )
        l_lim = mhr_model.limit_loss(out["model_params"]) * cfg.w_limits

        # 4. Anisotropic edge-preserving high-order temporal smoothness:
        #    light in image plane (X, Y) to preserve crisp footwork; 3.5x stronger along weakly-observable depth Z!
        l_temp = torch.tensor(0.0, device=dev)
        if T >= 2:
            # Penalize spurious camera-depth velocity on body joints (extra 2x focus on feet 13:21!)
            vel_3d_z = k70_cam[1:, :21, 2] - k70_cam[:-1, :21, 2]
            vel_ft_z = k70_cam[1:, 13:21, 2] - k70_cam[:-1, 13:21, 2]
            vel_wr_z = k70_cam[1:, [41, 62], 2] - k70_cam[:-1, [41, 62], 2]
            l_temp = l_temp + (
                F.huber_loss(vel_3d_z, torch.zeros_like(vel_3d_z), delta=0.025)
                + 1.5 * F.huber_loss(vel_ft_z, torch.zeros_like(vel_ft_z), delta=0.018)
                + 0.4 * F.huber_loss(vel_wr_z, torch.zeros_like(vel_wr_z), delta=0.040)
            ) * (cfg.w_vel_3d_z * (fps / 30.0))
        if T >= 3:
            acc_3d = k70_cam[2:, :21] - 2.0 * k70_cam[1:-1, :21] + k70_cam[:-2, :21]
            acc_wr = k70_cam[2:, [41, 62]] - 2.0 * k70_cam[1:-1, [41, 62]] + k70_cam[:-2, [41, 62]]
            l_acc_xy = F.huber_loss(acc_3d[..., :2], torch.zeros_like(acc_3d[..., :2]), delta=0.018)
            l_acc_z = F.huber_loss(acc_3d[..., 2], torch.zeros_like(acc_3d[..., 2]), delta=0.012) * cfg.w_acc_3d_z_mult
            l_acc_wr = (
                F.huber_loss(acc_wr[..., :2], torch.zeros_like(acc_wr[..., :2]), delta=0.028)
                + F.huber_loss(acc_wr[..., 2], torch.zeros_like(acc_wr[..., 2]), delta=0.018) * cfg.w_acc_3d_z_mult
            ) * 0.4
            l_temp = l_temp + (l_acc_xy + l_acc_z + l_acc_wr) * (cfg.w_acc_3d * dt_scale)
            acc_b = bpose_rot_opt[2:] - 2.0 * bpose_rot_opt[1:-1] + bpose_rot_opt[:-2]
            l_temp = l_temp + F.huber_loss(acc_b, torch.zeros_like(acc_b), delta=0.05) * (cfg.w_acc_pose * dt_scale)
            acc_h = hand_opt[2:] - 2.0 * hand_opt[1:-1] + hand_opt[:-2]
            l_temp = l_temp + F.huber_loss(acc_h, torch.zeros_like(acc_h), delta=0.07) * (cfg.w_acc_hand * dt_scale)
            acc_g = grot6d_opt[2:] - 2.0 * grot6d_opt[1:-1] + grot6d_opt[:-2]
            l_temp = l_temp + F.huber_loss(acc_g, torch.zeros_like(acc_g), delta=0.035) * (cfg.w_acc_grot * dt_scale)
            acc_t = camt_opt[2:] - 2.0 * camt_opt[1:-1] + camt_opt[:-2]
            l_temp = l_temp + (
                acc_t[:, :2].square().mean() * 0.4 + acc_t[:, 2].square().mean() * 1.8
            ) * (cfg.w_acc_camt * dt_scale)
            vel_z = camt_opt[1:, 2] - camt_opt[:-1, 2]
            # Huber vel_z (delta ~ 2.4 m/s) smoothly damps depth pumping while preserving fast sprints!
            l_temp = l_temp + (
                2.0 * F.huber_loss(vel_z, torch.zeros_like(vel_z), delta=0.08 * (30.0 / max(fps, 1.0)))
            ) * (cfg.w_vel_z * (fps / 30.0))
        if T >= 4:
            jerk_3d = (
                k70_cam[3:, :21]
                - 3.0 * k70_cam[2:-1, :21]
                + 3.0 * k70_cam[1:-2, :21]
                - k70_cam[:-3, :21]
            )
            l_temp = l_temp + (
                F.huber_loss(jerk_3d[..., :2], torch.zeros_like(jerk_3d[..., :2]), delta=0.015)
                + F.huber_loss(jerk_3d[..., 2], torch.zeros_like(jerk_3d[..., 2]), delta=0.010) * cfg.w_acc_3d_z_mult
            ) * (cfg.w_jerk_3d * dt_scale)
            if cfg.w_jerk_camt_z > 0.0:
                jerk_tz = camt_opt[3:, 2] - 3.0 * camt_opt[2:-1, 2] + 3.0 * camt_opt[1:-2, 2] - camt_opt[:-3, 2]
                l_temp = l_temp + jerk_tz.square().mean() * (cfg.w_jerk_camt_z * dt_scale)

        return l_2d + l_3d + l_pose + l_hand + l_id + l_lim + l_temp

    # ---- STAGE A: Kinematic Alignment + Identity Lock ----
    param_groups = [
        {"params": [camt_opt], "lr": 0.022 * z_lr_scale},
        {"params": [grot6d_opt], "lr": 0.022},
        {"params": [bpose_rot_opt], "lr": 0.028},
        {"params": [hand_opt], "lr": 0.020},
    ]
    if not freeze_identity:
        param_groups.append({"params": [shape_opt, scale_opt, bpose_trans_opt], "lr": 0.010})
    base_lrs = [pg["lr"] for pg in param_groups]
    opt1 = torch.optim.Adam(param_groups)

    for it in range(cfg.iters_stage1):
        opt1.zero_grad(set_to_none=True)
        out, k2d, _ = eval_seq(need_verts=False)
        loss = base_losses(out, k2d)
        loss.backward()
        decay = 0.5 * (1.0 + np.cos(np.pi * it / max(1, cfg.iters_stage1)))
        for pg, blr in zip(opt1.param_groups, base_lrs, strict=True):
            pg["lr"] = blr * (0.12 + 0.88 * decay)
        opt1.step()

    # ---- Floor Plane & 3-State Slide-Aware Contact Calibration on Clean Stage-A Sole Mesh ----
    with torch.no_grad():
        out_a, _, _ = eval_seq(need_verts=True)
        verts_a = out_a["verts"]
        k70_a = out_a["kps70"].cpu().numpy()
        lh_v = verts_a[:, mhr_model.left_heel_verts].cpu().numpy()
        lf_v = verts_a[:, mhr_model.left_fore_verts].cpu().numpy()
        rh_v = verts_a[:, mhr_model.right_heel_verts].cpu().numpy()
        rf_v = verts_a[:, mhr_model.right_fore_verts].cpu().numpy()
        ls_v = verts_a[:, mhr_model.left_sole_verts].cpu().numpy()
        rs_v = verts_a[:, mhr_model.right_sole_verts].cpu().numpy()

    if fixed_floor_cal is not None:
        floor_cal = fixed_floor_cal
    else:
        floor_cal = calibrate_floor_and_gravity(
            ls_v,
            rs_v,
            k70_a,
            R_w2c=R_w2c,
            visual_roll_rad=visual_roll_rad,
            visual_roll_conf=visual_roll_conf,
            scene_up_cam=scene_up_cam,
            scene_up_conf=scene_up_conf,
            feet_visible=feet_visible,
            valid_mask=v_mask_np if has_sparse else None,
        )
    contacts = classify_foot_contacts(
        lh_v,
        lf_v,
        rh_v,
        rf_v,
        kp2d_mhr70,
        k70_a,
        K_fullimg,
        floor_cal,
        shoe_flow_px,
        shoe_flow_valid,
        fps=fps,
        R_w2c=R_w2c,
        feet_visible=feet_visible,
        valid_mask=v_mask_np if has_sparse else None,
    )

    # ---- STAGE B: Floor-Grounded, Slide-Aware & Ballistic Physics Refinement ----
    # Sub-stage B1 (first half): Continuous soft-floor grounding (Geman-McClure on lowest sole height)
    #   + zero penetration -> fixes pose-dependent monocular depth wobble along the camera ray
    #   WITHOUT pulling real jumps down!
    # Mid-stage Re-calibration: Re-calibrate floor plane & 3-state contacts now that depth wobble is gone!
    # Sub-stage B2 (second half): Exact part-level grounding + floor-ray depth + planted zero-skating
    #   + sliding optical-flow velocity matching + ballistic flight gravity prior!
    sole_parts = (
        (mhr_model.left_heel_verts, 0, 0),
        (mhr_model.left_fore_verts, 0, 1),
        (mhr_model.right_heel_verts, 1, 0),
        (mhr_model.right_fore_verts, 1, 1),
    )
    all_sole_idx = torch.cat([mhr_model.left_sole_verts, mhr_model.right_sole_verts], dim=0)
    heel_conf = torch.stack([kp2d_conf[:, 17], kp2d_conf[:, 20]], dim=1).clamp(0, 1)
    fore_conf = torch.stack(
        [0.5 * (kp2d_conf[:, 15] + kp2d_conf[:, 16]), 0.5 * (kp2d_conf[:, 18] + kp2d_conf[:, 19])], dim=1
    ).clamp(0, 1)
    use_static_ground = cfg.static_cam and (R_w2c is None)

    def _extract_runs(mask_1d: np.ndarray, min_len: int = 2) -> list[tuple[int, int]]:
        runs: list[tuple[int, int]] = []
        i = 0
        n = len(mask_1d)
        while i < n:
            if mask_1d[i]:
                j = i + 1
                while j < n and mask_1d[j]:
                    j += 1
                if j - i >= min_len:
                    runs.append((i, j))
                i = j
            else:
                i += 1
        return runs

    def _ground_tensors(fcal: FloorCalibration, ca: ContactAnalysis):
        u0 = torch.from_numpy(fcal.up_cam).float().to(dev)
        if R_w2c is not None:
            Rt = torch.from_numpy(R_w2c.astype(np.float32)).to(dev)
            ut = torch.einsum("tij,j->ti", Rt, u0)
        else:
            ut = u0[None, :].expand(T, -1)
        planted_runs = [
            [_extract_runs((ca.foot_state[:, s] == 1) & ca.part_contact[:, s, k], min_len=2) for k in range(2)]
            for s in range(2)
        ]
        flight_runs = _extract_runs(ca.is_flight, min_len=2)
        return (
            u0,
            ut,
            float(fcal.floor_d),
            torch.from_numpy(ca.part_contact.astype(np.float32)).to(dev),
            torch.from_numpy((ca.foot_state == 1).astype(np.float32)).to(dev),
            torch.from_numpy((ca.foot_state == 2).astype(np.float32)).to(dev),
            torch.from_numpy(ca.is_flight.astype(np.float32)).to(dev),
            torch.from_numpy(ca.floor_hit[:, :, 0].astype(np.float32)).to(dev),
            torch.from_numpy((0.5 * (ca.floor_hit[:, :, 1] + ca.floor_hit[:, :, 2])).astype(np.float32)).to(dev),
            torch.from_numpy((ca.floor_vel_mps / fps).astype(np.float32)).to(dev),
            torch.from_numpy(ca.shoe_flow_valid.astype(np.float32)).to(dev),
            planted_runs,
            flight_runs,
        )

    (
        up0, up_t, floor_d, part_c, planted_m, sliding_m, flight_m,
        hit_heel, hit_fore, flow_disp_3d, flow_ok, planted_runs, flight_runs,
    ) = _ground_tensors(floor_cal, contacts)

    # Freeze identity (shape, scale, bone-stretch) during Stage B so floor-grounding moves
    # root trajectory & joint angles rather than stretching leg bones downward toward the floor!
    shape_opt.requires_grad_(False)
    scale_opt.requires_grad_(False)
    bpose_trans_opt.requires_grad_(False)
    # Skip Stage-B floor/contact optimization cleanly when feet are cropped out of frame
    stage2_iters = cfg.iters_stage2 if feet_visible else 0
    pg2 = [
        {"params": [camt_opt], "lr": 0.018 * z_lr_scale},
        {"params": [grot6d_opt], "lr": 0.014},
        {"params": [bpose_rot_opt], "lr": 0.016},
        {"params": [hand_opt], "lr": 0.008},
    ]
    base_lrs2 = [pg["lr"] for pg in pg2]
    opt2 = torch.optim.Adam(pg2)

    # Precompute Stage-A reference rays for grazing-angle floor-ray conditioning:
    # Intersecting a pixel ray with a floor at grazing angle sin(alpha) = |ray . up| < 0.14 (< 8 deg)
    # amplifies small floor/2D errors by 1/sin(alpha) into 30-60 cm depth bias -> ramp smoothly to 0!
    heel_px_t = torch.stack([kp2d_tgt[:, 17], kp2d_tgt[:, 20]], dim=1)  # (T, 2, 2)
    fore_px_t = torch.stack(
        [0.5 * (kp2d_tgt[:, 15] + kp2d_tgt[:, 16]), 0.5 * (kp2d_tgt[:, 18] + kp2d_tgt[:, 19])], dim=1
    )
    def _ray_conditioning(px_t: torch.Tensor, u0: torch.Tensor) -> torch.Tensor:
        rx = (px_t[..., 0] - cx) / fx
        ry = (px_t[..., 1] - cy) / fy
        rays = torch.stack([rx, ry, torch.ones_like(rx)], dim=-1)
        rays = F.normalize(rays, dim=-1)
        sin_a = (rays @ u0).abs()
        return ((sin_a - 0.14) / 0.18).clamp(0.0, 1.0).square()

    ray_cond_heel = _ray_conditioning(heel_px_t, up0)
    ray_cond_fore = _ray_conditioning(fore_px_t, up0)

    # Stationary shoe optical-flow pairs (< 0.9 px/frame) for rapid 1-frame hop touchdown stabilization!
    if T >= 2:
        fspd_np = np.where(
            shoe_flow_valid & np.isfinite(shoe_flow_px).all(axis=-1),
            np.linalg.norm(shoe_flow_px, axis=-1),
            999.0,
        )
        stat_flow_pair = torch.from_numpy((fspd_np < 0.90).astype(np.float32)).to(dev)  # (T-1, 2, 2)
    else:
        stat_flow_pair = torch.zeros((0, 2, 2), dtype=torch.float32, device=dev)

    mid_iter = stage2_iters // 2
    for it in range(stage2_iters):
        # Mid-stage floor & contact re-calibration once depth wobble has settled!
        if it == mid_iter and stage2_iters >= 2:
            with torch.no_grad():
                out_m, _, _ = eval_seq(need_verts=True)
                vm = out_m["verts"]
                k70_m = out_m["kps70"].cpu().numpy()
                if fixed_floor_cal is None:
                    floor_cal = calibrate_floor_and_gravity(
                        vm[:, mhr_model.left_sole_verts].cpu().numpy(),
                        vm[:, mhr_model.right_sole_verts].cpu().numpy(),
                        k70_m,
                        R_w2c=R_w2c,
                        visual_roll_rad=visual_roll_rad,
                        visual_roll_conf=visual_roll_conf,
                        scene_up_cam=scene_up_cam,
                        scene_up_conf=scene_up_conf,
                        feet_visible=feet_visible,
                        valid_mask=v_mask_np if has_sparse else None,
                    )
                contacts = classify_foot_contacts(
                    vm[:, mhr_model.left_heel_verts].cpu().numpy(),
                    vm[:, mhr_model.left_fore_verts].cpu().numpy(),
                    vm[:, mhr_model.right_heel_verts].cpu().numpy(),
                    vm[:, mhr_model.right_fore_verts].cpu().numpy(),
                    kp2d_mhr70,
                    k70_m,
                    K_fullimg,
                    floor_cal,
                    shoe_flow_px,
                    shoe_flow_valid,
                    fps=fps,
                    R_w2c=R_w2c,
                    feet_visible=feet_visible,
                    valid_mask=v_mask_np if has_sparse else None,
                )
                (
                    up0, up_t, floor_d, part_c, planted_m, sliding_m, flight_m,
                    hit_heel, hit_fore, flow_disp_3d, flow_ok, planted_runs, flight_runs,
                ) = _ground_tensors(floor_cal, contacts)
                ray_cond_heel = _ray_conditioning(heel_px_t, up0)
                ray_cond_fore = _ray_conditioning(fore_px_t, up0)

        opt2.zero_grad(set_to_none=True)
        out, k2d, _ = eval_seq(need_verts=True)
        loss = base_losses(out, k2d)
        verts = out["verts"]
        k70_cam = out["kps70"]

        # 5. Zero floor penetration on ALL 974 sole vertices
        sole_v = verts[:, all_sole_idx]  # (T, V_sole, 3)
        h_sole = torch.einsum("tvc,tc->tv", sole_v, up_t) - floor_d
        l_pen = (vm_t[:, None] * F.relu(-h_sole).square()).mean() * cfg.w_floor_pen

        # 5b. Continuous Geman-McClure soft-grounding on lowest sole vertex per frame:
        #     pulls grounded depth-drifted frames cleanly to y=0 while disabled on confirmed flight
        #     OR inverted/floorwork frames (where hands/head sit lower than feet)!
        w_min_all = torch.softmax(-h_sole * 60.0, dim=-1)
        h_min_frame = (w_min_all * h_sole).sum(dim=-1)  # (T,)
        upper_h_t = torch.einsum("tkc,tc->tk", k70_cam[:, [0, 5, 6, 7, 8, 41, 62]], up_t).min(dim=-1).values - floor_d
        feet_low_m = (h_min_frame < (upper_h_t + 0.08)).float()
        h_pos = F.relu(h_min_frame)
        non_fl = (1.0 - flight_m) * feet_low_m * vm_t
        l_soft_g = (non_fl * (h_pos.square() / (h_pos.square() + 0.12 ** 2))).mean() * cfg.w_soft_ground

        # 6. Part-aware contact grounding (heel & forefoot independently -> preserves heel-toe pivots!)
        l_ch = torch.tensor(0.0, device=dev)
        part_centers = [[None, None], [None, None]]
        for v_ids, s, k in sole_parts:
            pv = verts[:, v_ids]  # (T, Vp, 3)
            hp = torch.einsum("tvc,tc->tv", pv, up_t) - floor_d  # (T, Vp)
            w_low = torch.softmax(-hp * 60.0, dim=-1)
            h_low = (w_low * hp).sum(dim=-1)  # (T,)
            c_low = (w_low[..., None] * pv).sum(dim=1)  # (T, 3)
            part_centers[s][k] = c_low
            l_ch = l_ch + (part_c[:, s, k] * h_low.square()).mean()
        l_ch = l_ch * (0.25 * cfg.w_contact_height)

        # 7. Floor-ray depth anchoring + planted zero-skating + sliding optical-flow velocity (static cam)
        l_ground_xy = torch.tensor(0.0, device=dev)
        if use_static_ground:
            heel_kp = torch.stack([k70_cam[:, 17], k70_cam[:, 20]], dim=1)
            fore_kp = torch.stack(
                [0.5 * (k70_cam[:, 15] + k70_cam[:, 16]), 0.5 * (k70_cam[:, 18] + k70_cam[:, 19])], dim=1
            )
            for s in range(2):
                for k, kp_pt, hit_tgt, conf_k, rcond in (
                    (0, heel_kp[:, s], hit_heel[:, s], heel_conf[:, s], ray_cond_heel[:, s]),
                    (1, fore_kp[:, s], hit_fore[:, s], fore_conf[:, s], ray_cond_fore[:, s]),
                ):
                    diff = kp_pt - hit_tgt
                    diff_horiz = diff - (diff @ up0)[:, None] * up0[None, :]
                    w_ray = part_c[:, s, k] * conf_k * rcond
                    l_ground_xy = l_ground_xy + (
                        w_ray * F.huber_loss(diff_horiz, torch.zeros_like(diff_horiz), delta=0.06, reduction="none").sum(-1)
                    ).mean() * (0.25 * cfg.w_floor_ray)

                if T >= 2:
                    pair_planted = planted_m[:-1, s] * planted_m[1:, s]
                    pair_sliding = sliding_m[:-1, s] * sliding_m[1:, s]
                    # Also directly stabilize heel & big-toe keypoints when foot is planted!
                    kp_pair_ids = (17, 15) if s == 0 else (20, 18)
                    for k in range(2):
                        c_pt = part_centers[s][k]
                        dc = c_pt[1:] - c_pt[:-1]
                        dc_horiz = dc - (dc @ up0)[:, None] * up0[None, :]
                        pair_c = part_c[:-1, s, k] * part_c[1:, s, k]
                        any_c = torch.maximum(part_c[:-1, s, k], part_c[1:, s, k])
                        kp_pt = k70_cam[:, kp_pair_ids[k]]
                        dk = kp_pt[1:] - kp_pt[:-1]
                        dk_horiz = dk - (dk @ up0)[:, None] * up0[None, :]
                        # Planted consecutive pairs OR brief optical-flow-verified stationary touchdowns!
                        w_pin = torch.maximum(pair_planted * pair_c, 0.7 * stat_flow_pair[:, s, k] * any_c)
                        l_ground_xy = l_ground_xy + (
                            w_pin * (0.5 * dc_horiz.square().sum(-1) + 0.5 * dk_horiz.square().sum(-1))
                        ).mean() * (0.25 * cfg.w_planted_skate * dt_scale)
                        w_sl = pair_sliding * pair_c * flow_ok[:, s, k]
                        fl_err = dc_horiz - flow_disp_3d[:, s, k]
                        l_ground_xy = l_ground_xy + (
                            w_sl * F.huber_loss(fl_err, torch.zeros_like(fl_err), delta=0.025, reduction="none").sum(-1)
                        ).mean() * (0.25 * cfg.w_slide_flow * dt_scale)

                        # Contiguous planted-segment centroid pinning (eigenvalue-1.0 zero slow drift!):
                        # Translation-invariant across each planted interval [t0, t1), leaving slides/hops 100% free.
                        runs_sk = planted_runs[s][k]
                        if runs_sk:
                            c_h = c_pt - (c_pt @ up0)[:, None] * up0[None, :]
                            k_h = kp_pt - (kp_pt @ up0)[:, None] * up0[None, :]
                            seg_pen = torch.tensor(0.0, device=dev)
                            for t0, t1 in runs_sk:
                                dc_seg = c_h[t0:t1] - c_h[t0:t1].mean(dim=0, keepdim=True)
                                dk_seg = k_h[t0:t1] - k_h[t0:t1].mean(dim=0, keepdim=True)
                                seg_pen = seg_pen + (
                                    0.5 * F.huber_loss(dc_seg, torch.zeros_like(dc_seg), delta=0.05, reduction="none").sum(-1)
                                    + 0.5 * F.huber_loss(dk_seg, torch.zeros_like(dk_seg), delta=0.05, reduction="none").sum(-1)
                                ).sum()
                            seg_w = cfg.w_seg_pin * (0.45 if it < mid_iter else 1.0)
                            l_ground_xy = l_ground_xy + (seg_pen / float(T)) * (0.25 * seg_w)

        # 8. Ballistic flight physics:
        #    (a) Vertical gravity: pelvis acc_up = -9.81 m/s^2
        #    (b) Newton's 1st Law horizontal inertia: acc_horiz = 0 AND linear takeoff->landing bridge!
        l_flight = torch.tensor(0.0, device=dev)
        if T >= 3 and float(flight_m[1:-1].sum()) > 0.5:
            pelvis = 0.5 * (k70_cam[:, 9] + k70_cam[:, 10])
            h_pel = (pelvis * up_t).sum(dim=-1)
            # In m/frame^2 units (consistent with w_acc_camt!): target acc = -9.81 / fps^2
            acc_up_f = h_pel[2:] - 2.0 * h_pel[1:-1] + h_pel[:-2]
            g_target_f = -9.81 / (fps * fps)
            f_mid = flight_m[:-2] * flight_m[1:-1] * flight_m[2:]
            if float(f_mid.sum()) > 0.5:
                l_flight = l_flight + (
                    f_mid * F.huber_loss(acc_up_f, torch.full_like(acc_up_f, g_target_f), delta=0.008, reduction="none")
                ).mean() * (cfg.w_flight_gravity * dt_scale * 20.0)
                if use_static_ground:
                    pel_h = pelvis - (pelvis @ up0)[:, None] * up0[None, :]
                    acc_h = pel_h[2:] - 2.0 * pel_h[1:-1] + pel_h[:-2]
                    l_flight = l_flight + (
                        f_mid * F.huber_loss(acc_h, torch.zeros_like(acc_h), delta=0.015, reduction="none").sum(-1)
                    ).mean() * (cfg.w_flight_horiz * dt_scale)
            if use_static_ground and flight_runs:
                pel_h = pelvis - (pelvis @ up0)[:, None] * up0[None, :]
                bridge_pen = torch.tensor(0.0, device=dev)
                for t0, t1 in flight_runs:
                    if t0 > 0 and t1 < T:
                        alpha = torch.linspace(1.0, float(t1 - t0), t1 - t0, device=dev) / float(t1 - t0 + 1)
                        p_lin = (1.0 - alpha[:, None]) * pel_h[t0 - 1 : t0] + alpha[:, None] * pel_h[t1 : t1 + 1]
                        err_h = pel_h[t0:t1] - p_lin
                        bridge_pen = bridge_pen + F.huber_loss(
                            err_h, torch.zeros_like(err_h), delta=0.05, reduction="none"
                        ).sum(-1).sum()
                l_flight = l_flight + (bridge_pen / float(T)) * (cfg.w_flight_horiz * (0.5 if it < mid_iter else 1.0))

        total = loss + l_pen + l_soft_g + l_ch + l_ground_xy + l_flight
        total.backward()
        decay = 0.5 * (1.0 + np.cos(np.pi * it / max(1, stage2_iters)))
        for pg, blr in zip(opt2.param_groups, base_lrs2, strict=True):
            pg["lr"] = blr * (0.015 + 0.985 * decay)
        opt2.step()

    # ---- STAGE C: Dedicated Hand & Wrist Polish (Body, Legs, Feet, & World Trajectory 100% Frozen!) ----
    # Optimizes ONLY the 6 forearm-twist/wrist DOFs (r/l lowarm_twist, wrist_ry, wrist_rz) and 108 finger DOFs
    # using hand-scale normalized 2D wrist-relative finger positions & phalanx bone vectors, validity-weighted
    # anisotropic 3D finger priors, all 54 MHR anatomical finger limits, and 3D finger smoothness!
    if cfg.iters_stage3 > 0:
        wrist_idxs_t = torch.tensor(WRIST_BODY_IDXS, device=dev, dtype=torch.long)
        g_euler_frozen, _ = rot6d_to_zyx_euler(grot6d_opt.detach())
        bp_frozen = full_bpose().detach().clone()
        sc_frozen = scale_opt.detach()
        sh_frozen = shape_opt.detach()
        ct_frozen = camt_opt.detach()

        wrist_init_c = bp_frozen[:, wrist_idxs_t].clone()
        wrist_opt = wrist_init_c.clone().requires_grad_(True)
        hand_c_opt = hand_opt.detach().clone().requires_grad_(True)
        pg3 = [
            {"params": [wrist_opt], "lr": 0.024},
            {"params": [hand_c_opt], "lr": 0.026},
        ]
        base_lrs3 = [pg["lr"] for pg in pg3]
        opt3 = torch.optim.Adam(pg3)

        lf_idx_l = list(_L_FINGER_IDXS)
        rf_idx_l = list(_R_FINGER_IDXS)
        lb_p = [p for p, _ in _L_HAND_BONES]
        lb_c = [c for _, c in _L_HAND_BONES]
        rb_p = [p for p, _ in _R_HAND_BONES]
        rb_c = [c for _, c in _R_HAND_BONES]

        # Precompute per-bone 2D weights (min of parent & child hand-scale weights)
        w_l_all = torch.cat([w_lf20, torch.ones((T, 1), device=dev)], dim=1)  # local 0..19=42..61, 20=wrist(62)
        w_r_all = torch.cat([w_rf20, torch.ones((T, 1), device=dev)], dim=1)  # local 0..19=21..40, 20=wrist(41)
        lb_w = torch.minimum(
            w_l_all[:, [p - 42 for p in lb_p]],
            w_l_all[:, [c - 42 for c in lb_c]],
        )  # (T, 20)
        rb_w = torch.minimum(
            w_r_all[:, [p - 21 for p in rb_p]],
            w_r_all[:, [c - 21 for c in rb_c]],
        )  # (T, 20)

        tgt_l_abs = kp2d_tgt[:, lf_idx_l] / hand_scales_t[:, 0:1, None]
        tgt_r_abs = kp2d_tgt[:, rf_idx_l] / hand_scales_t[:, 1:2, None]
        tgt_l_rel = (kp2d_tgt[:, lf_idx_l] - kp2d_tgt[:, _L_WRIST_IDX : _L_WRIST_IDX + 1]) / hand_scales_t[:, 0:1, None]
        tgt_r_rel = (kp2d_tgt[:, rf_idx_l] - kp2d_tgt[:, _R_WRIST_IDX : _R_WRIST_IDX + 1]) / hand_scales_t[:, 1:2, None]
        tgt_lb = (kp2d_tgt[:, lb_c] - kp2d_tgt[:, lb_p]) / hand_scales_t[:, 0:1, None]
        tgt_rb = (kp2d_tgt[:, rb_c] - kp2d_tgt[:, rb_p]) / hand_scales_t[:, 1:2, None]

        for it in range(cfg.iters_stage3):
            opt3.zero_grad(set_to_none=True)
            bp_c = bp_frozen.clone()
            bp_c[:, wrist_idxs_t] = wrist_opt
            out_c = mhr_model(
                g_euler_frozen,
                bp_c,
                hand_c_opt,
                sc_frozen,
                sh_frozen,
                cam_t=ct_frozen,
                apply_correctives=False,
                camera_frame=True,
                return_verts=False,
                return_jrots=False,
            )
            k70_c = out_c["kps70"]
            z_safe = k70_c[..., 2].clamp(min=0.25)
            k2d_c = torch.stack([fx * k70_c[..., 0] / z_safe + cx, fy * k70_c[..., 1] / z_safe + cy], dim=-1)

            # 1a. Hand-scale absolute 2D finger reprojection (lands fingertips directly onto image pixels!)
            pred_l_abs = k2d_c[:, lf_idx_l] / hand_scales_t[:, 0:1, None]
            pred_r_abs = k2d_c[:, rf_idx_l] / hand_scales_t[:, 1:2, None]
            l_h2d_abs = 0.5 * (
                (w_lf20 * _gmof(pred_l_abs - tgt_l_abs, 0.16)).mean()
                + (w_rf20 * _gmof(pred_r_abs - tgt_r_abs, 0.16)).mean()
            ) * cfg.w_hand_2d_abs

            # 1b. Hand-scale wrist-relative 2D finger reprojection (locks wrist orientation & relative hand shape!)
            pred_l_rel = (k2d_c[:, lf_idx_l] - k2d_c[:, _L_WRIST_IDX : _L_WRIST_IDX + 1]) / hand_scales_t[:, 0:1, None]
            pred_r_rel = (k2d_c[:, rf_idx_l] - k2d_c[:, _R_WRIST_IDX : _R_WRIST_IDX + 1]) / hand_scales_t[:, 1:2, None]
            l_h2d_rel = 0.5 * (
                (w_lf20 * _gmof(pred_l_rel - tgt_l_rel, 0.14)).mean()
                + (w_rf20 * _gmof(pred_r_rel - tgt_r_rel, 0.14)).mean()
            ) * cfg.w_hand_2d_rel

            # 2. Hand-scale 2D finger phalanx bone vectors (locks exact curls, spreads & thumb opposition!)
            pred_lb = (k2d_c[:, lb_c] - k2d_c[:, lb_p]) / hand_scales_t[:, 0:1, None]
            pred_rb = (k2d_c[:, rb_c] - k2d_c[:, rb_p]) / hand_scales_t[:, 1:2, None]
            l_h2d_bone = 0.5 * (
                (lb_w * _gmof(pred_lb - tgt_lb, 0.11)).mean()
                + (rb_w * _gmof(pred_rb - tgt_rb, 0.11)).mean()
            ) * cfg.w_hand_2d_bone

            # 3. Validity-weighted anisotropic wrist-relative 3D finger prior (light XY, strong Z depth!)
            f3d_l = k70_c[:, lf_idx_l] - k70_c[:, _L_WRIST_IDX : _L_WRIST_IDX + 1]
            f3d_r = k70_c[:, rf_idx_l] - k70_c[:, _R_WRIST_IDX : _R_WRIST_IDX + 1]
            l_h3d_l = (
                hand_valid_w[:, 0:1, None]
                * (
                    0.5 * F.huber_loss(f3d_l[..., :2], k3d_lf_prior[..., :2], delta=0.018, reduction="none").mean(dim=-1, keepdim=True)
                    + cfg.w_hand_3d_z_mult * F.huber_loss(f3d_l[..., 2:3], k3d_lf_prior[..., 2:3], delta=0.014, reduction="none")
                )
            ).mean()
            l_h3d_r = (
                hand_valid_w[:, 1:2, None]
                * (
                    0.5 * F.huber_loss(f3d_r[..., :2], k3d_rf_prior[..., :2], delta=0.018, reduction="none").mean(dim=-1, keepdim=True)
                    + cfg.w_hand_3d_z_mult * F.huber_loss(f3d_r[..., 2:3], k3d_rf_prior[..., 2:3], delta=0.014, reduction="none")
                )
            ).mean()
            l_h3d = 0.5 * (l_h3d_l + l_h3d_r) * cfg.w_hand_3d

            # 4. Validity-weighted hand/wrist parameter priors + all 54 MHR anatomical hand/wrist limits
            l_hp = 0.5 * (
                (hand_valid_w[:, 0:1] * F.huber_loss(hand_c_opt[:, :54], hand_prior[:, :54], delta=0.35, reduction="none")).mean()
                + (hand_valid_w[:, 1:2] * F.huber_loss(hand_c_opt[:, 54:], hand_prior[:, 54:], delta=0.35, reduction="none")).mean()
            ) * cfg.w_prior_hand
            l_wp = F.huber_loss(wrist_opt, wrist_init_c, delta=0.45) * 14.0
            l_hlim = mhr_model.limit_loss(out_c["model_params"]) * 35.0

            # 5. Dedicated wrist-relative 3D finger smoothness (vel Z, accel, jerk) + wrist/hand angular smoothness
            l_htemp = torch.tensor(0.0, device=dev)
            f3d_both = torch.cat([f3d_l, f3d_r], dim=1)  # (T, 40, 3)
            if T >= 2:
                fvel_z = f3d_both[1:, :, 2] - f3d_both[:-1, :, 2]
                l_htemp = l_htemp + F.huber_loss(fvel_z, torch.zeros_like(fvel_z), delta=0.008) * (
                    cfg.w_hand_vel_z * (fps / 30.0)
                )
            if T >= 3:
                facc = f3d_both[2:] - 2.0 * f3d_both[1:-1] + f3d_both[:-2]
                l_htemp = l_htemp + (
                    F.huber_loss(facc[..., :2], torch.zeros_like(facc[..., :2]), delta=0.006)
                    + 2.5 * F.huber_loss(facc[..., 2], torch.zeros_like(facc[..., 2]), delta=0.005)
                ) * (cfg.w_hand_acc_3d * dt_scale)
                w_acc = wrist_opt[2:] - 2.0 * wrist_opt[1:-1] + wrist_opt[:-2]
                h_acc = hand_c_opt[2:] - 2.0 * hand_c_opt[1:-1] + hand_c_opt[:-2]
                l_htemp = l_htemp + (
                    F.huber_loss(w_acc, torch.zeros_like(w_acc), delta=0.05) * cfg.w_hand_acc_wrist
                    + F.huber_loss(h_acc, torch.zeros_like(h_acc), delta=0.06) * cfg.w_hand_acc_param
                ) * dt_scale
            if T >= 4:
                fjerk = f3d_both[3:] - 3.0 * f3d_both[2:-1] + 3.0 * f3d_both[1:-2] - f3d_both[:-3]
                l_htemp = l_htemp + (
                    F.huber_loss(fjerk[..., :2], torch.zeros_like(fjerk[..., :2]), delta=0.005)
                    + 2.5 * F.huber_loss(fjerk[..., 2], torch.zeros_like(fjerk[..., 2]), delta=0.004)
                ) * (cfg.w_hand_jerk_3d * dt_scale)

            h_loss = l_h2d_abs + l_h2d_rel + l_h2d_bone + l_h3d + l_hp + l_wp + l_hlim + l_htemp
            h_loss.backward()
            decay = 0.5 * (1.0 + np.cos(np.pi * it / max(1, cfg.iters_stage3)))
            for pg, blr in zip(opt3.param_groups, base_lrs3, strict=True):
                pg["lr"] = blr * (0.05 + 0.95 * decay)
            opt3.step()

        with torch.no_grad():
            bpose_rot_opt[:, wrist_idxs_t] = wrist_opt.detach()
            hand_opt.copy_(hand_c_opt.detach())

    # Final evaluation with pose correctives enabled + clean separate incam/global temporal polish!
    def _smooth_mhr_params(g6: torch.Tensor, bp: torch.Tensor, hp: torch.Tensor, ct: torch.Tensor, sig_s: float):
        if sig_s <= 0.0 or T < 5:
            return g6, bp, hp, ct
        from scipy.ndimage import gaussian_filter1d

        sig = sig_s * fps
        g6_s = torch.from_numpy(gaussian_filter1d(g6.cpu().numpy(), sigma=sig, axis=0, mode="nearest").astype(np.float32)).to(dev)
        bp_s = bp.clone()
        bp_s[:, :124] = torch.from_numpy(gaussian_filter1d(bp[:, :124].cpu().numpy(), sigma=sig, axis=0, mode="nearest").astype(np.float32)).to(dev)
        hp_s = torch.from_numpy(gaussian_filter1d(hp.cpu().numpy(), sigma=sig, axis=0, mode="nearest").astype(np.float32)).to(dev)
        ct_s = torch.from_numpy(gaussian_filter1d(ct.cpu().numpy(), sigma=sig * 1.15, axis=0, mode="nearest").astype(np.float32)).to(dev)
        return g6_s, bp_s, hp_s, ct_s

    with torch.no_grad():
        g6_raw = grot6d_opt.detach().clone()
        bp_raw = full_bpose().detach().clone()
        hp_raw = hand_opt.detach().clone()
        ct_raw = camt_opt.detach().clone()

        g6_in, bp_in, hp_in, ct_in = _smooth_mhr_params(g6_raw, bp_raw, hp_raw, ct_raw, cfg.smooth_incam_s)
        g_euler_in, _ = rot6d_to_zyx_euler(g6_in)
        out_in = mhr_model(
            g_euler_in, bp_in, hp_in, scale_opt, shape_opt,
            cam_t=ct_in, apply_correctives=True, camera_frame=True, return_verts=True, return_jrots=True,
        )
        if abs(cfg.smooth_global_s - cfg.smooth_incam_s) > 1e-4:
            g6_gl, bp_gl, hp_gl, ct_gl = _smooth_mhr_params(g6_raw, bp_raw, hp_raw, ct_raw, cfg.smooth_global_s)
            g_euler_gl, _ = rot6d_to_zyx_euler(g6_gl)
            out_gl = mhr_model(
                g_euler_gl, bp_gl, hp_gl, scale_opt, shape_opt,
                cam_t=ct_gl, apply_correctives=True, camera_frame=True, return_verts=True, return_jrots=True,
            )
        else:
            out_gl = out_in

        verts_f = out_gl["verts"]
        k70_f = out_gl["kps70"].cpu().numpy()
        lh_v = verts_f[:, mhr_model.left_heel_verts].cpu().numpy()
        lf_v = verts_f[:, mhr_model.left_fore_verts].cpu().numpy()
        rh_v = verts_f[:, mhr_model.right_heel_verts].cpu().numpy()
        rf_v = verts_f[:, mhr_model.right_fore_verts].cpu().numpy()
        ls_v = verts_f[:, mhr_model.left_sole_verts].cpu().numpy()
        rs_v = verts_f[:, mhr_model.right_sole_verts].cpu().numpy()

    if fixed_floor_cal is not None:
        floor_final = fixed_floor_cal
    else:
        floor_final = calibrate_floor_and_gravity(
            ls_v,
            rs_v,
            k70_f,
            R_w2c=R_w2c,
            visual_roll_rad=visual_roll_rad,
            visual_roll_conf=visual_roll_conf,
            scene_up_cam=scene_up_cam,
            scene_up_conf=scene_up_conf,
            feet_visible=feet_visible,
            valid_mask=v_mask_np if has_sparse else None,
        )
    contacts_final = classify_foot_contacts(
        lh_v,
        lf_v,
        rh_v,
        rf_v,
        kp2d_mhr70,
        k70_f,
        K_fullimg,
        floor_final,
        shoe_flow_px,
        shoe_flow_valid,
        fps=fps,
        R_w2c=R_w2c,
        feet_visible=feet_visible,
        valid_mask=v_mask_np if has_sparse else None,
    )

    opt_params = {
        "global_rot": g_euler_in.cpu().numpy().astype(np.float32),
        "body_pose": bp_in.cpu().numpy().astype(np.float32),
        "hand": hp_in.cpu().numpy().astype(np.float32),
        "scale": scale_opt.detach().cpu().numpy().astype(np.float32),
        "shape": shape_opt.detach().cpu().numpy().astype(np.float32),
        "cam_t": ct_in.cpu().numpy().astype(np.float32),
        "kps70_cam": out_in["kps70"].cpu().numpy().astype(np.float32),
        "jcoords_cam": out_in["jcoords"].cpu().numpy().astype(np.float32),
        "jrots_native": out_in["jrots_native"].cpu().numpy().astype(np.float32),
        "verts_cam": out_in["verts"].cpu().numpy().astype(np.float32),
        "kps70_cam_smooth": k70_f.astype(np.float32),
        "jcoords_cam_smooth": out_gl["jcoords"].cpu().numpy().astype(np.float32),
        "jrots_native_smooth": out_gl["jrots_native"].cpu().numpy().astype(np.float32),
        "verts_cam_smooth": verts_f.cpu().numpy().astype(np.float32),
    }
    return opt_params, floor_final, contacts_final


def optimize_sequence(
    mhr_model: MHRBodyModel,
    sam_init: dict[str, np.ndarray],
    kp2d_mhr70: np.ndarray,
    flip_err: np.ndarray,
    boxes: np.ndarray,
    K_fullimg: np.ndarray,
    fps: float,
    cfg: OptimizerConfig,
    R_w2c: np.ndarray | None,
    visual_roll_rad: float | None,
    visual_roll_conf: float,
    shoe_flow_px: np.ndarray,
    shoe_flow_valid: np.ndarray,
    scene_up_cam: np.ndarray | None = None,
    scene_up_conf: float = 0.0,
    valid_mask: np.ndarray | None = None,
    occ_weight: np.ndarray | None = None,
    fixed_floor_cal: FloorCalibration | None = None,
    warm_start: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], FloorCalibration, ContactAnalysis]:
    """Optimize arbitrary-length sequence (single pass for T <= chunk_size, blended overlapping chunks if longer)."""
    T = len(kp2d_mhr70)
    # Auto-cap chunk_size on low-VRAM GPUs (6-11 GB) so Stage-B 18k-vertex mesh autograd never OOMs
    eff_chunk = cfg.chunk_size
    if cfg.chunk_size == 512:
        vram_gb = gpu_vram_gb(mhr_model.scale_mean.device)
        if vram_gb is not None:
            if vram_gb < 7.5:
                eff_chunk = 96
            elif vram_gb < 9.5:
                eff_chunk = 160
            elif vram_gb < 16.0:
                eff_chunk = 256
    if eff_chunk != cfg.chunk_size:
        cfg = OptimizerConfig(**{**cfg.__dict__, "chunk_size": eff_chunk, "chunk_overlap": min(cfg.chunk_overlap, eff_chunk // 4)})
    if T <= cfg.chunk_size:
        return _optimize_window(
            mhr_model,
            sam_init,
            kp2d_mhr70,
            flip_err,
            boxes,
            K_fullimg,
            fps,
            cfg,
            R_w2c,
            visual_roll_rad,
            visual_roll_conf,
            shoe_flow_px,
            shoe_flow_valid,
            scene_up_cam=scene_up_cam,
            scene_up_conf=scene_up_conf,
            valid_mask=valid_mask,
            occ_weight=occ_weight,
            fixed_floor_cal=fixed_floor_cal,
            warm_start=warm_start,
        )

    # Long video: optimize overlapping windows with a single shared identity (median shape/scale)
    vm_full = np.ones(T, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    vm_idx = vm_full if vm_full.any() else np.ones(T, dtype=bool)
    if warm_start is not None and "shape" in warm_start and "scale" in warm_start:
        shared_shape = np.asarray(warm_start["shape"], dtype=np.float32).reshape(1, -1)
        shared_scale = np.asarray(warm_start["scale"], dtype=np.float32).reshape(1, -1)
    else:
        shared_shape = np.median(sam_init["shape"][vm_idx], axis=0, keepdims=True).astype(np.float32)
        shared_scale = np.median(sam_init["scale"][vm_idx], axis=0, keepdims=True).astype(np.float32)
    stride = cfg.chunk_size - cfg.chunk_overlap

    grot_acc = np.zeros((T, 6), dtype=np.float64)
    bpose_acc = np.zeros((T, 130), dtype=np.float64)
    hand_acc = np.zeros((T, 108), dtype=np.float64)
    camt_acc = np.zeros((T, 3), dtype=np.float64)
    w_acc = np.zeros(T, dtype=np.float64)

    starts = list(range(0, T, stride))
    if starts[-1] + cfg.chunk_size < T:
        starts.append(max(0, T - cfg.chunk_size))

    # Disable per-chunk post-smoothing so incam & global smoothing are applied ONCE after blending
    cfg_chunk = OptimizerConfig(**{**cfg.__dict__, "smooth_incam_s": 0.0, "smooth_global_s": 0.0})

    for ci, s in enumerate(starts):
        e = min(T, s + cfg.chunk_size)
        sub_sam = {k: v[s:e] for k, v in sam_init.items()}
        sub_R = R_w2c[s:e] if R_w2c is not None else None
        sub_vm = vm_full[s:e] if valid_mask is not None else None
        sub_occ = occ_weight[s:e] if occ_weight is not None else None
        sub_warm = None
        if warm_start is not None:
            sub_warm = {
                k: (v[s:e] if isinstance(v, np.ndarray) and len(v) == T else v)
                for k, v in warm_start.items()
            }
        opt_w, _, _ = _optimize_window(
            mhr_model,
            sub_sam,
            kp2d_mhr70[s:e],
            flip_err[s:e],
            boxes[s:e],
            K_fullimg[s:e],
            fps,
            cfg_chunk,
            sub_R,
            visual_roll_rad,
            visual_roll_conf,
            shoe_flow_px[s : max(s, e - 1)],
            shoe_flow_valid[s : max(s, e - 1)],
            shared_shape_init=shared_shape,
            shared_scale_init=shared_scale,
            freeze_identity=(ci > 0),
            scene_up_cam=scene_up_cam,
            scene_up_conf=scene_up_conf,
            valid_mask=sub_vm,
            occ_weight=sub_occ,
            fixed_floor_cal=fixed_floor_cal,
            warm_start=sub_warm,
        )
        if ci == 0:
            shared_shape = opt_w["shape"]
            shared_scale = opt_w["scale"]

        L = e - s
        win_w = np.ones(L, dtype=np.float64)
        if s > 0:
            ramp = min(cfg.chunk_overlap, L)
            win_w[:ramp] = np.linspace(0.05, 1.0, ramp)
        if e < T:
            ramp = min(cfg.chunk_overlap, L)
            win_w[-ramp:] = np.linspace(1.0, 0.05, ramp)

        rm = zyx_euler_to_rotmat(torch.from_numpy(opt_w["global_rot"]))
        r6 = rotmat_to_rot6d(rm).numpy()
        grot_acc[s:e] += win_w[:, None] * r6
        bpose_acc[s:e] += win_w[:, None] * opt_w["body_pose"]
        hand_acc[s:e] += win_w[:, None] * opt_w["hand"]
        camt_acc[s:e] += win_w[:, None] * opt_w["cam_t"]
        w_acc[s:e] += win_w

    grot6d_full = torch.from_numpy((grot_acc / w_acc[:, None]).astype(np.float32))
    g_euler_full, _ = rot6d_to_zyx_euler(grot6d_full)
    bpose_full = (bpose_acc / w_acc[:, None]).astype(np.float32)
    hand_full = (hand_acc / w_acc[:, None]).astype(np.float32)
    camt_full = (camt_acc / w_acc[:, None]).astype(np.float32)

    # Re-evaluate MHR in chunks for exact full-sequence mesh, joints, floor, and contacts
    dev = mhr_model.scale_mean.device
    sh_t = torch.from_numpy(shared_shape).to(dev)
    sc_t = torch.from_numpy(shared_scale).to(dev)

    def _eval_full(g6_np, bp_np, hp_np, ct_np):
        ge, _ = rot6d_to_zyx_euler(torch.from_numpy(g6_np.astype(np.float32)))
        k70_l, jc_l, jr_l, v_l = [], [], [], []
        with torch.no_grad():
            for s in range(0, T, 256):
                e = min(T, s + 256)
                o = mhr_model(
                    ge[s:e].to(dev),
                    torch.from_numpy(bp_np[s:e]).to(dev),
                    torch.from_numpy(hp_np[s:e]).to(dev),
                    sc_t,
                    sh_t,
                    cam_t=torch.from_numpy(ct_np[s:e]).to(dev),
                    apply_correctives=True,
                    camera_frame=True,
                    return_verts=True,
                    return_jrots=True,
                )
                k70_l.append(o["kps70"].cpu().numpy())
                jc_l.append(o["jcoords"].cpu().numpy())
                jr_l.append(o["jrots_native"].cpu().numpy())
                v_l.append(o["verts"].cpu().numpy())
        return (
            ge.numpy().astype(np.float32),
            np.concatenate(k70_l, axis=0).astype(np.float32),
            np.concatenate(jc_l, axis=0).astype(np.float32),
            np.concatenate(jr_l, axis=0).astype(np.float32),
            np.concatenate(v_l, axis=0).astype(np.float32),
        )

    g6_base = (grot_acc / w_acc[:, None]).astype(np.float32)

    def _smooth_full_np(sig_s: float):
        if sig_s <= 0.0 or T < 5:
            return g6_base, bpose_full, hand_full, camt_full
        from scipy.ndimage import gaussian_filter1d

        sig = sig_s * fps
        g6_s = gaussian_filter1d(g6_base, sigma=sig, axis=0, mode="nearest").astype(np.float32)
        bp_s = bpose_full.copy()
        bp_s[:, :124] = gaussian_filter1d(bp_s[:, :124], sigma=sig, axis=0, mode="nearest").astype(np.float32)
        hp_s = gaussian_filter1d(hand_full, sigma=sig, axis=0, mode="nearest").astype(np.float32)
        ct_s = gaussian_filter1d(camt_full, sigma=sig * 1.15, axis=0, mode="nearest").astype(np.float32)
        return g6_s, bp_s, hp_s, ct_s

    g6_in, bp_in, hp_in, ct_in = _smooth_full_np(cfg.smooth_incam_s)
    ge_in, k70_in, jc_in, jr_in, v_in = _eval_full(g6_in, bp_in, hp_in, ct_in)
    if abs(cfg.smooth_global_s - cfg.smooth_incam_s) > 1e-4:
        g6_gl, bp_gl, hp_gl, ct_gl = _smooth_full_np(cfg.smooth_global_s)
        _, k70_f, jc_f, jr_f, verts_f = _eval_full(g6_gl, bp_gl, hp_gl, ct_gl)
    else:
        k70_f, jc_f, jr_f, verts_f = k70_in, jc_in, jr_in, v_in

    ls_idx = mhr_model.left_sole_verts.cpu().numpy()
    rs_idx = mhr_model.right_sole_verts.cpu().numpy()
    lh_idx = mhr_model.left_heel_verts.cpu().numpy()
    lf_idx = mhr_model.left_fore_verts.cpu().numpy()
    rh_idx = mhr_model.right_heel_verts.cpu().numpy()
    rf_idx = mhr_model.right_fore_verts.cpu().numpy()

    feet_visible_full = has_visible_feet(kp2d_mhr70, valid_mask=vm_full if valid_mask is not None else None)
    if fixed_floor_cal is not None:
        floor_final = fixed_floor_cal
    else:
        floor_final = calibrate_floor_and_gravity(
            verts_f[:, ls_idx],
            verts_f[:, rs_idx],
            k70_f,
            R_w2c=R_w2c,
            visual_roll_rad=visual_roll_rad,
            visual_roll_conf=visual_roll_conf,
            scene_up_cam=scene_up_cam,
            scene_up_conf=scene_up_conf,
            feet_visible=feet_visible_full,
            valid_mask=vm_full if valid_mask is not None else None,
        )
    contacts_final = classify_foot_contacts(
        verts_f[:, lh_idx],
        verts_f[:, lf_idx],
        verts_f[:, rh_idx],
        verts_f[:, rf_idx],
        kp2d_mhr70,
        k70_f,
        K_fullimg,
        floor_final,
        shoe_flow_px,
        shoe_flow_valid,
        fps=fps,
        R_w2c=R_w2c,
        feet_visible=feet_visible_full,
        valid_mask=vm_full if valid_mask is not None else None,
    )

    opt_params = {
        "global_rot": ge_in,
        "body_pose": bp_in,
        "hand": hp_in,
        "scale": shared_scale,
        "shape": shared_shape,
        "cam_t": ct_in,
        "kps70_cam": k70_in,
        "jcoords_cam": jc_in,
        "jrots_native": jr_in,
        "verts_cam": v_in,
        "kps70_cam_smooth": k70_f,
        "jcoords_cam_smooth": jc_f,
        "jrots_native_smooth": jr_f,
        "verts_cam_smooth": verts_f,
    }
    return opt_params, floor_final, contacts_final


# ---- Multi-Person Scene Coupling: Cross-Person Occlusion & 3D Collision Avoidance ----

# 16 anatomical collision spheres derived directly from MHR-70 camera-space keypoints:
# (head, upper-chest, mid-torso, pelvis, L/R shoulders, L/R elbows, L/R wrists, L/R thighs, L/R knees, L/R ankles)
_COLLISION_RADII = (
    0.110,  # 0: head
    0.160,  # 1: upper chest
    0.160,  # 2: mid torso
    0.160,  # 3: pelvis
    0.105,  # 4: left shoulder
    0.105,  # 5: right shoulder
    0.080,  # 6: left elbow
    0.080,  # 7: right elbow
    0.065,  # 8: left wrist
    0.065,  # 9: right wrist
    0.100,  # 10: left mid-thigh
    0.100,  # 11: right mid-thigh
    0.085,  # 12: left knee
    0.085,  # 13: right knee
    0.070,  # 14: left ankle
    0.070,  # 15: right ankle
)
# Higher weight on core body parts (head/chest/torso/pelvis) than distal limbs
_COLLISION_WEIGHTS = (
    1.25, 1.50, 1.50, 1.50,
    1.10, 1.10, 0.85, 0.85,
    0.65, 0.65, 1.00, 1.00,
    0.85, 0.85, 0.70, 0.70,
)


def extract_collision_spheres(kps70: torch.Tensor) -> torch.Tensor:
    """Compute 16 anatomical body-part collision sphere centers (..., 16, 3) from MHR-70 keypoints."""
    sh_mid = 0.5 * (kps70[..., 5, :] + kps70[..., 6, :])
    hip_mid = 0.5 * (kps70[..., 9, :] + kps70[..., 10, :])
    mid_torso = 0.5 * (sh_mid + hip_mid)
    l_thigh = 0.5 * (kps70[..., 9, :] + kps70[..., 11, :])
    r_thigh = 0.5 * (kps70[..., 10, :] + kps70[..., 12, :])
    return torch.stack(
        [
            kps70[..., 0, :],   # head
            sh_mid,             # upper chest
            mid_torso,          # mid torso
            hip_mid,            # pelvis
            kps70[..., 5, :],   # L shoulder
            kps70[..., 6, :],   # R shoulder
            kps70[..., 7, :],   # L elbow
            kps70[..., 8, :],   # R elbow
            kps70[..., 62, :],  # L wrist
            kps70[..., 41, :],  # R wrist
            l_thigh,            # L thigh
            r_thigh,            # R thigh
            kps70[..., 11, :],  # L knee
            kps70[..., 12, :],  # R knee
            kps70[..., 13, :],  # L ankle
            kps70[..., 14, :],  # R ankle
        ],
        dim=-2,
    )


def compute_interperson_collision_loss(
    kps70_list: list[torch.Tensor],
    valid_masks: list[torch.Tensor],
    margin_m: float = 0.0,
) -> tuple[torch.Tensor, float, int]:
    """Differentiable pairwise inter-person 3D sphere-penetration loss on co-visible frames.

    Returns `(loss, max_penetration_m, num_colliding_frame_pairs)`.
    Returns exact zero loss and zero gradient when no body-part spheres overlap.
    """
    N = len(kps70_list)
    dev = kps70_list[0].device
    zero = torch.tensor(0.0, device=dev, dtype=torch.float32)
    if N < 2:
        return zero, 0.0, 0

    radii = torch.tensor(_COLLISION_RADII, device=dev, dtype=torch.float32)
    pw = torch.tensor(_COLLISION_WEIGHTS, device=dev, dtype=torch.float32)
    min_dist = radii[:, None] + radii[None, :] + float(margin_m)  # (16, 16)
    pair_w = 0.5 * (pw[:, None] + pw[None, :])  # (16, 16)

    spheres = [extract_collision_spheres(k) for k in kps70_list]  # each (T, 16, 3)
    total_loss = zero
    max_pen = 0.0
    n_coll_frames = 0
    n_pairs = 0

    for i in range(N):
        for j in range(i + 1, N):
            co = valid_masks[i] & valid_masks[j]
            if not bool(co.any()):
                continue
            n_pairs += 1
            ci = spheres[i][co]  # (Tc, 16, 3)
            cj = spheres[j][co]  # (Tc, 16, 3)
            diff = ci[:, :, None, :] - cj[:, None, :, :]  # (Tc, 16, 16, 3)
            dist = torch.sqrt(diff.square().sum(dim=-1) + 1e-8)  # (Tc, 16, 16)
            pen = F.relu(min_dist[None, :, :] - dist)  # (Tc, 16, 16)
            frame_max = pen.amax(dim=(-1, -2))
            cur_max = float(frame_max.max().detach().item())
            if cur_max > max_pen:
                max_pen = cur_max
            n_coll_frames += int((frame_max > 0.005).sum().detach().item())
            total_loss = total_loss + (pair_w[None, :, :] * pen.square()).sum(dim=(-1, -2)).mean()

    if n_pairs > 0:
        total_loss = total_loss / float(n_pairs)
    return total_loss, max_pen, n_coll_frames


def compute_cross_person_occlusion_weights(
    boxes_list: list[np.ndarray],
    valid_masks: list[np.ndarray],
    depths_list: list[np.ndarray],
    kp2d_list: list[np.ndarray],
    flip_err_list: list[np.ndarray],
    proj_prior_2d_list: list[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Attenuate occluded background-person 2D keypoints that overlap a closer foreground person.

    Prevents limb-snapping when a background dancer passes behind a foreground dancer:
    - If person `i` is behind person `j` (`z_i > z_j + 0.15 m`) and keypoint `k` of `i` falls
      inside `j`'s tightened box:
        * Snapped onto `j`'s same joint or elevated Flip-TTA error -> strong attenuation (0.05..0.25)
        * Otherwise occluded behind `j` -> gentle attenuation (0.55) so 3D prior + temporal smoothness hold!
    """
    N = len(boxes_list)
    T = len(boxes_list[0]) if N > 0 else 0
    weights = [np.ones((T, 70), dtype=np.float32) for _ in range(N)]
    if N < 2 or T == 0:
        return weights

    for i in range(N):
        vi = np.asarray(valid_masks[i], dtype=bool)
        zi = np.asarray(depths_list[i], dtype=np.float32)
        kpi = kp2d_list[i]  # (T, 70, 3)
        fei = flip_err_list[i]  # (T, 70)
        pri = proj_prior_2d_list[i] if proj_prior_2d_list is not None else None

        for j in range(N):
            if i == j:
                continue
            vj = np.asarray(valid_masks[j], dtype=bool)
            zj = np.asarray(depths_list[j], dtype=np.float32)
            bj = boxes_list[j]  # (T, 4)
            kpj = kp2d_list[j]

            # Background person i behind foreground person j by at least 15 cm
            behind = vi & vj & (zi > zj + 0.15)
            if not behind.any():
                continue

            for t in np.flatnonzero(behind):
                # Quick 2D box overlap check before per-keypoint inspection
                bi = boxes_list[i][t]
                bx1, by1, bx2, by2 = bj[t]
                if bi[2] <= bx1 or bx2 <= bi[0] or bi[3] <= by1 or by2 <= bi[1]:
                    continue
                # Tightened foreground torso/body core box (inset 10% X, 5% Y)
                bw = bx2 - bx1
                bh = by2 - by1
                tx1, tx2 = bx1 + 0.10 * bw, bx2 - 0.10 * bw
                ty1, ty2 = by1 + 0.05 * bh, by2 - 0.05 * bh
                if tx2 <= tx1 or ty2 <= ty1:
                    continue

                xy_i = kpi[t, :, :2]  # (70, 2)
                in_fg = (xy_i[:, 0] >= tx1) & (xy_i[:, 0] <= tx2) & (xy_i[:, 1] >= ty1) & (xy_i[:, 1] <= ty2)
                if not in_fg.any():
                    continue

                # Check if background keypoint snapped onto foreground person's same joint
                dist_to_j = np.linalg.norm(xy_i - kpj[t, :, :2], axis=-1)
                snap_thresh = max(14.0, 0.045 * bh)
                snapped = in_fg & (kpj[t, :, 2] > 0.30) & (dist_to_j < snap_thresh)
                if pri is not None:
                    dist_to_prior = np.linalg.norm(xy_i - pri[t], axis=-1)
                    snapped = snapped & (dist_to_j < 0.70 * dist_to_prior)

                high_flip = in_fg & (fei[t] > max(10.0, 0.025 * bh))
                w_cur = weights[i][t]
                w_cur[in_fg] = np.minimum(w_cur[in_fg], 0.55)
                w_cur[high_flip] = np.minimum(w_cur[high_flip], 0.22)
                w_cur[snapped] = np.minimum(w_cur[snapped], 0.05)

    return weights


def refine_multi_person_joint(
    mhr_model: MHRBodyModel,
    opt_params_list: list[dict[str, np.ndarray]],
    kp2d_list: list[np.ndarray],
    flip_err_list: list[np.ndarray],
    boxes_list: list[np.ndarray],
    valid_masks: list[np.ndarray],
    occ_weights_list: list[np.ndarray],
    contacts_list: list[ContactAnalysis],
    shared_floor_cal: FloorCalibration,
    K_fullimg: np.ndarray,
    fps: float,
    cfg: OptimizerConfig,
    R_w2c: np.ndarray | None = None,
    iters_joint: int = 65,
    w_collision: float = 25000.0,
) -> tuple[list[dict[str, np.ndarray]], dict[str, float | int]]:
    """Joint GPU multi-person refinement resolving 3D inter-person collisions on the shared floor.

    Skips immediately (zero perturbation) if no co-visible person pair penetrates by > 5 mm.
    Preserves 2D reprojection, Stage-B poses, shared floor non-penetration, and temporal smoothness
    while smoothly separating colliding body spheres (primarily along ambiguous camera depth Z).
    """
    N = len(opt_params_list)
    T = len(kp2d_list[0]) if N > 0 else 0
    dev = mhr_model.scale_mean.device
    if N < 2 or T == 0 or iters_joint <= 0:
        return opt_params_list, {"ran": False, "max_pen_before_mm": 0.0, "max_pen_after_mm": 0.0, "colliding_frames_before": 0, "colliding_frames_after": 0}

    vm_tensors = [torch.from_numpy(np.asarray(v, dtype=bool)).to(dev) for v in valid_masks]
    kps_before = [torch.from_numpy(p["kps70_cam"].astype(np.float32)).to(dev) for p in opt_params_list]
    with torch.no_grad():
        _, max_pen_before, coll_before = compute_interperson_collision_loss(kps_before, vm_tensors)

    if max_pen_before <= 0.005:
        return opt_params_list, {
            "ran": False,
            "max_pen_before_mm": round(max_pen_before * 1000.0, 2),
            "max_pen_after_mm": round(max_pen_before * 1000.0, 2),
            "colliding_frames_before": int(coll_before),
            "colliding_frames_after": int(coll_before),
        }

    # Optimize in windows if T > chunk_size (rare, but keeps VRAM bounded cleanly)
    win_sz = min(T, cfg.chunk_size)
    stride = max(1, win_sz - cfg.chunk_overlap)
    starts = list(range(0, T, stride))
    if starts[-1] + win_sz < T:
        starts.append(max(0, T - win_sz))

    # Accumulate blended parameters per person
    g6_acc = [np.zeros((T, 6), dtype=np.float64) for _ in range(N)]
    bp_acc = [np.zeros((T, 130), dtype=np.float64) for _ in range(N)]
    ct_acc = [np.zeros((T, 3), dtype=np.float64) for _ in range(N)]
    w_acc = np.zeros(T, dtype=np.float64)

    all_sole_idx = torch.cat([mhr_model.left_sole_verts, mhr_model.right_sole_verts], dim=0)
    up0 = torch.from_numpy(shared_floor_cal.up_cam.astype(np.float32)).to(dev)
    floor_d = float(shared_floor_cal.floor_d)
    dt_scale = (fps / 30.0) ** 2

    for s in starts:
        e = min(T, s + win_sz)
        L = e - s
        K_w = torch.from_numpy(K_fullimg[s:e].astype(np.float32)).to(dev)
        fx, fy, cx, cy = K_w[:, 0, 0:1], K_w[:, 1, 1:2], K_w[:, 0, 2:3], K_w[:, 1, 2:3]
        if R_w2c is not None:
            Rt = torch.from_numpy(R_w2c[s:e].astype(np.float32)).to(dev)
            up_t = torch.einsum("tij,j->ti", Rt, up0)
        else:
            up_t = up0[None, :].expand(L, -1)

        # Build per-person trainable variables initialized at Stage B
        g6_opts, g6_refs = [], []
        bpr_opts, bpr_refs, bpt_froz = [], [], []
        ct_opts, ct_refs = [], []
        sh_froz, sc_froz, hand_froz = [], [], []
        kp2d_tgts, w2d_list, bbox_hs, vm_w, vm_f, grounded_w = [], [], [], [], [], []
        param_groups = []

        for i in range(N):
            p = opt_params_list[i]
            ge_i = torch.from_numpy(p["global_rot"][s:e].astype(np.float32)).to(dev)
            g6_ref = rotmat_to_rot6d(zyx_euler_to_rotmat(ge_i)).detach()
            g6_opt = g6_ref.clone().requires_grad_(True)
            bp_full = torch.from_numpy(p["body_pose"][s:e].astype(np.float32)).to(dev)
            bpr_ref = bp_full[:, :124].detach()
            bpr_opt = bpr_ref.clone().requires_grad_(True)
            bpt_f = bp_full[:, 124:130].detach()
            ct_ref = torch.from_numpy(p["cam_t"][s:e].astype(np.float32)).to(dev)
            ct_opt = ct_ref.clone().requires_grad_(True)

            g6_opts.append(g6_opt)
            g6_refs.append(g6_ref)
            bpr_opts.append(bpr_opt)
            bpr_refs.append(bpr_ref)
            bpt_froz.append(bpt_f)
            ct_opts.append(ct_opt)
            ct_refs.append(ct_ref)
            sh_froz.append(torch.from_numpy(p["shape"].astype(np.float32)).to(dev))
            sc_froz.append(torch.from_numpy(p["scale"].astype(np.float32)).to(dev))
            hand_froz.append(torch.from_numpy(p["hand"][s:e].astype(np.float32)).to(dev))

            kp_t = torch.from_numpy(kp2d_list[i][s:e, :, :2].astype(np.float32)).to(dev)
            conf_t = torch.from_numpy(kp2d_list[i][s:e, :, 2].astype(np.float32)).to(dev)
            ferr_t = torch.from_numpy(flip_err_list[i][s:e].astype(np.float32)).to(dev)
            bh_t = torch.from_numpy((boxes_list[i][s:e, 3] - boxes_list[i][s:e, 1]).astype(np.float32)).to(dev).clamp(min=32.0)
            occ_t = torch.from_numpy(occ_weights_list[i][s:e].astype(np.float32)).to(dev)
            vm_i = vm_tensors[i][s:e]
            vm_fi = vm_i.float()
            w2d_i = _keypoint_weights(conf_t, ferr_t, bh_t, dev) * occ_t * vm_fi[:, None]

            kp2d_tgts.append(kp_t)
            w2d_list.append(w2d_i)
            bbox_hs.append(bh_t)
            vm_w.append(vm_i)
            vm_f.append(vm_fi)
            gr_i = torch.from_numpy(contacts_list[i].foot_contact[s:e].any(axis=1).astype(np.float32)).to(dev) * vm_fi
            grounded_w.append(gr_i)

            z_med = float(ct_ref[vm_i, 2].median().item()) if bool(vm_i.any()) else 4.0
            z_lr = float(np.clip(z_med / 4.5, 1.0, 4.0))
            param_groups.extend(
                [
                    {"params": [ct_opt], "lr": 0.015 * z_lr},
                    {"params": [g6_opt], "lr": 0.008},
                    {"params": [bpr_opt], "lr": 0.010},
                ]
            )

        base_lrs = [pg["lr"] for pg in param_groups]
        opt_j = torch.optim.Adam(param_groups)

        for it in range(iters_joint):
            opt_j.zero_grad(set_to_none=True)
            k70_cur: list[torch.Tensor] = []
            loss_indiv = torch.tensor(0.0, device=dev)

            for i in range(N):
                ge_i, _ = rot6d_to_zyx_euler(g6_opts[i])
                bp_i = torch.cat([bpr_opts[i], bpt_froz[i]], dim=1)
                out_i = mhr_model(
                    ge_i,
                    bp_i,
                    hand_froz[i],
                    sc_froz[i],
                    sh_froz[i],
                    cam_t=ct_opts[i],
                    apply_correctives=False,
                    camera_frame=True,
                    return_verts=True,
                    return_jrots=False,
                )
                k70 = out_i["kps70"]
                verts = out_i["verts"]
                k70_cur.append(k70)

                # 2D reprojection preservation (keeps meshes locked to pixels while pushing along ray Z!)
                z_safe = k70[..., 2].clamp(min=0.25)
                k2d = torch.stack([fx * k70[..., 0] / z_safe + cx, fy * k70[..., 1] / z_safe + cy], dim=-1)
                r2d = (k2d - kp2d_tgts[i]) / bbox_hs[i][:, None, None]
                l_2d = (w2d_list[i] * _gmof(r2d, 0.055)).mean() * cfg.w_reproj

                # Gentle anchor to Stage-B solution (so only colliding frames/people move!)
                l_anc = (
                    F.huber_loss(ct_opts[i], ct_refs[i], delta=0.08) * 180.0
                    + F.huber_loss(bpr_opts[i], bpr_refs[i], delta=0.20) * 180.0
                    + F.huber_loss(g6_opts[i], g6_refs[i], delta=0.15) * 220.0
                    + mhr_model.limit_loss(out_i["model_params"]) * cfg.w_limits
                )

                # Shared floor non-penetration & grounded sole height preservation
                sole_v = verts[:, all_sole_idx]
                h_sole = torch.einsum("tvc,tc->tv", sole_v, up_t) - floor_d
                l_pen = (vm_f[i][:, None] * F.relu(-h_sole).square()).mean() * cfg.w_floor_pen
                w_min = torch.softmax(-h_sole * 60.0, dim=-1)
                h_min = (w_min * h_sole).sum(dim=-1)
                l_gr = (grounded_w[i] * h_min.square()).mean() * 2500.0

                # Temporal smoothness so depth separation propagates cleanly without frame pops
                l_tmp = torch.tensor(0.0, device=dev)
                if L >= 2:
                    vel_t = ct_opts[i][1:] - ct_opts[i][:-1]
                    l_tmp = l_tmp + vel_t[:, 2].square().mean() * (800.0 * (fps / 30.0))
                if L >= 3:
                    acc_t = ct_opts[i][2:] - 2.0 * ct_opts[i][1:-1] + ct_opts[i][:-2]
                    l_tmp = l_tmp + (acc_t[:, :2].square().mean() * 0.4 + acc_t[:, 2].square().mean() * 1.8) * (
                        cfg.w_acc_camt * dt_scale
                    )
                    acc_b = bpr_opts[i][2:] - 2.0 * bpr_opts[i][1:-1] + bpr_opts[i][:-2]
                    l_tmp = l_tmp + F.huber_loss(acc_b, torch.zeros_like(acc_b), delta=0.05) * (cfg.w_acc_pose * dt_scale)

                loss_indiv = loss_indiv + l_2d + l_anc + l_pen + l_gr + l_tmp

            l_coll, _, _ = compute_interperson_collision_loss(k70_cur, vm_w, margin_m=0.015)
            total = (loss_indiv / float(N)) + l_coll * w_collision
            total.backward()
            decay = 0.5 * (1.0 + np.cos(np.pi * it / max(1, iters_joint)))
            for pg, blr in zip(opt_j.param_groups, base_lrs, strict=True):
                pg["lr"] = blr * (0.08 + 0.92 * decay)
            opt_j.step()

        win_w = np.ones(L, dtype=np.float64)
        if s > 0:
            ramp = min(cfg.chunk_overlap, L)
            win_w[:ramp] = np.linspace(0.05, 1.0, ramp)
        if e < T:
            ramp = min(cfg.chunk_overlap, L)
            win_w[-ramp:] = np.linspace(1.0, 0.05, ramp)
        w_acc[s:e] += win_w

        with torch.no_grad():
            for i in range(N):
                g6_acc[i][s:e] += win_w[:, None] * g6_opts[i].detach().cpu().numpy()
                bp_i = torch.cat([bpr_opts[i], bpt_froz[i]], dim=1).detach().cpu().numpy()
                bp_acc[i][s:e] += win_w[:, None] * bp_i
                ct_acc[i][s:e] += win_w[:, None] * ct_opts[i].detach().cpu().numpy()

    # Write updated parameters & re-evaluate keypoints to measure final penetration
    updated_list: list[dict[str, np.ndarray]] = []
    kps_after: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(N):
            p_new = dict(opt_params_list[i])
            g6_f = torch.from_numpy((g6_acc[i] / w_acc[:, None]).astype(np.float32)).to(dev)
            ge_f, _ = rot6d_to_zyx_euler(g6_f)
            bp_f = (bp_acc[i] / w_acc[:, None]).astype(np.float32)
            ct_f = (ct_acc[i] / w_acc[:, None]).astype(np.float32)
            p_new["global_rot"] = ge_f.cpu().numpy().astype(np.float32)
            p_new["body_pose"] = bp_f
            p_new["cam_t"] = ct_f

            # Quick chunked forward for collision metric verification
            sh_t = torch.from_numpy(p_new["shape"].astype(np.float32)).to(dev)
            sc_t = torch.from_numpy(p_new["scale"].astype(np.float32)).to(dev)
            k_chunks = []
            for cs in range(0, T, 256):
                ce = min(T, cs + 256)
                o = mhr_model(
                    ge_f[cs:ce],
                    torch.from_numpy(bp_f[cs:ce]).to(dev),
                    torch.from_numpy(p_new["hand"][cs:ce]).to(dev),
                    sc_t,
                    sh_t,
                    cam_t=torch.from_numpy(ct_f[cs:ce]).to(dev),
                    apply_correctives=False,
                    camera_frame=True,
                    return_verts=False,
                    return_jrots=False,
                )
                k_chunks.append(o["kps70"])
            k_all = torch.cat(k_chunks, dim=0)
            p_new["kps70_cam"] = k_all.cpu().numpy().astype(np.float32)
            kps_after.append(k_all)
            updated_list.append(p_new)

        _, max_pen_after, coll_after = compute_interperson_collision_loss(kps_after, vm_tensors)

    diag = {
        "ran": True,
        "max_pen_before_mm": round(max_pen_before * 1000.0, 2),
        "max_pen_after_mm": round(max_pen_after * 1000.0, 2),
        "colliding_frames_before": int(coll_before),
        "colliding_frames_after": int(coll_after),
    }
    return updated_list, diag


def optimize_multi_person_scene(
    mhr_model: MHRBodyModel,
    sam_inits: list[dict[str, np.ndarray]],
    kp2d_list: list[np.ndarray],
    flip_err_list: list[np.ndarray],
    boxes_list: list[np.ndarray],
    valid_masks: list[np.ndarray],
    K_fullimg: np.ndarray,
    fps: float,
    cfg: OptimizerConfig,
    R_w2c: np.ndarray | None,
    visual_roll_rad: float | None,
    visual_roll_conf: float,
    shoe_flow_px_list: list[np.ndarray],
    shoe_flow_valid_list: list[np.ndarray],
    scene_up_cam: np.ndarray | None = None,
    scene_up_conf: float = 0.0,
    interperson_collision: bool = True,
) -> tuple[list[dict[str, np.ndarray]], FloorCalibration, list[ContactAnalysis], dict[str, float | int]]:
    """Jointly optimize N >= 1 people on ONE shared floor plane with occlusion & collision coupling.

    Pipeline stages:
      1. Cross-person 2D foreground-occlusion weight estimation (prevents limb-snapping).
      2. Stage A kinematic alignment & single-identity lock per person (zero smoothing yet).
      3. Pooled multi-person shared floor-plane calibration (`calibrate_shared_floor_and_gravity`).
      4. Stage B physics & shared-floor grounding per person (all locked onto the exact same floor!).
      5. Joint GPU inter-person 3D collision avoidance (when N >= 2 and interpenetration > 5 mm).
      6. Stage C dedicated hand & wrist polish per person + final matched incam/global mesh evaluation.
    """
    N = len(sam_inits)
    if N == 1:
        opt_p, fl, ca = optimize_sequence(
            mhr_model=mhr_model,
            sam_init=sam_inits[0],
            kp2d_mhr70=kp2d_list[0],
            flip_err=flip_err_list[0],
            boxes=boxes_list[0],
            K_fullimg=K_fullimg,
            fps=fps,
            cfg=cfg,
            R_w2c=R_w2c,
            visual_roll_rad=visual_roll_rad,
            visual_roll_conf=visual_roll_conf,
            shoe_flow_px=shoe_flow_px_list[0],
            shoe_flow_valid=shoe_flow_valid_list[0],
            scene_up_cam=scene_up_cam,
            scene_up_conf=scene_up_conf,
            valid_mask=valid_masks[0],
        )
        return [opt_p], fl, [ca], {"ran": False, "max_pen_before_mm": 0.0, "max_pen_after_mm": 0.0, "colliding_frames_before": 0, "colliding_frames_after": 0}

    # 1. Initial cross-person 2D foreground occlusion attenuation from SAM-3D-Body depth ordering
    init_depths = [s["pred_cam_t"][:, 2] for s in sam_inits]
    init_projs = [s["pred_keypoints_2d"] for s in sam_inits]
    occ_weights = compute_cross_person_occlusion_weights(
        boxes_list, valid_masks, init_depths, kp2d_list, flip_err_list, proj_prior_2d_list=init_projs
    )

    # 2. Stage A per person (locks shape/scale & kinematics; defer Stage B & C until shared floor exists!)
    cfg_a = OptimizerConfig(**{**cfg.__dict__, "iters_stage2": 0, "iters_stage3": 0, "smooth_incam_s": 0.0, "smooth_global_s": 0.0})
    stage_a_list: list[dict[str, np.ndarray]] = []
    ls_idx = mhr_model.left_sole_verts.cpu().numpy()
    rs_idx = mhr_model.right_sole_verts.cpu().numpy()
    left_soles_a: list[np.ndarray] = []
    right_soles_a: list[np.ndarray] = []
    kps70_a: list[np.ndarray] = []
    feet_vis_list: list[bool] = []

    for i in range(N):
        log.info("Optimizing Stage A (kinematics & identity): person %d/%d", i + 1, N)
        opt_a, _, _ = optimize_sequence(
            mhr_model=mhr_model,
            sam_init=sam_inits[i],
            kp2d_mhr70=kp2d_list[i],
            flip_err=flip_err_list[i],
            boxes=boxes_list[i],
            K_fullimg=K_fullimg,
            fps=fps,
            cfg=cfg_a,
            R_w2c=R_w2c,
            visual_roll_rad=visual_roll_rad,
            visual_roll_conf=visual_roll_conf,
            shoe_flow_px=shoe_flow_px_list[i],
            shoe_flow_valid=shoe_flow_valid_list[i],
            scene_up_cam=scene_up_cam,
            scene_up_conf=scene_up_conf,
            valid_mask=valid_masks[i],
            occ_weight=occ_weights[i],
        )
        stage_a_list.append(opt_a)
        left_soles_a.append(opt_a["verts_cam"][:, ls_idx])
        right_soles_a.append(opt_a["verts_cam"][:, rs_idx])
        kps70_a.append(opt_a["kps70_cam"])
        feet_vis_list.append(has_visible_feet(kp2d_list[i], valid_mask=valid_masks[i]))

    # 3. Calibrate ONE shared floor plane pooling all visible standing soles across ALL N people!
    shared_floor = calibrate_shared_floor_and_gravity(
        left_soles_a,
        right_soles_a,
        kps70_a,
        valid_masks=valid_masks,
        feet_visible_list=feet_vis_list,
        R_w2c=R_w2c,
        visual_roll_rad=visual_roll_rad,
        visual_roll_conf=visual_roll_conf,
        scene_up_cam=scene_up_cam,
        scene_up_conf=scene_up_conf,
    )
    log.info(
        "Calibrated shared floor plane across %d people (residual=%.1f mm, depth_span=%.2f m)",
        N,
        shared_floor.plane_residual_m * 1000.0,
        shared_floor.depth_span_m,
    )

    # Refresh cross-person occlusion weights using refined Stage-A depths
    a_depths = [p["cam_t"][:, 2] for p in stage_a_list]
    occ_weights = compute_cross_person_occlusion_weights(
        boxes_list, valid_masks, a_depths, kp2d_list, flip_err_list, proj_prior_2d_list=init_projs
    )

    # 4. Stage B per person locked onto `shared_floor` (defer Stage C & final smoothing until after collision pass)
    cfg_b = OptimizerConfig(**{**cfg.__dict__, "iters_stage1": 0, "iters_stage3": 0, "smooth_incam_s": 0.0, "smooth_global_s": 0.0})
    stage_b_list: list[dict[str, np.ndarray]] = []
    contacts_b_list: list[ContactAnalysis] = []
    for i in range(N):
        log.info("Optimizing Stage B (shared floor & contact physics): person %d/%d", i + 1, N)
        opt_b, _, ca_b = optimize_sequence(
            mhr_model=mhr_model,
            sam_init=sam_inits[i],
            kp2d_mhr70=kp2d_list[i],
            flip_err=flip_err_list[i],
            boxes=boxes_list[i],
            K_fullimg=K_fullimg,
            fps=fps,
            cfg=cfg_b,
            R_w2c=R_w2c,
            visual_roll_rad=visual_roll_rad,
            visual_roll_conf=visual_roll_conf,
            shoe_flow_px=shoe_flow_px_list[i],
            shoe_flow_valid=shoe_flow_valid_list[i],
            scene_up_cam=scene_up_cam,
            scene_up_conf=scene_up_conf,
            valid_mask=valid_masks[i],
            occ_weight=occ_weights[i],
            fixed_floor_cal=shared_floor,
            warm_start=stage_a_list[i],
        )
        stage_b_list.append(opt_b)
        contacts_b_list.append(ca_b)

    # 5. Joint inter-person 3D collision avoidance on shared floor
    if interperson_collision:
        log.info("Checking inter-person 3D collisions across %d people...", N)
        stage_b_list, coll_diag = refine_multi_person_joint(
            mhr_model=mhr_model,
            opt_params_list=stage_b_list,
            kp2d_list=kp2d_list,
            flip_err_list=flip_err_list,
            boxes_list=boxes_list,
            valid_masks=valid_masks,
            occ_weights_list=occ_weights,
            contacts_list=contacts_b_list,
            shared_floor_cal=shared_floor,
            K_fullimg=K_fullimg,
            fps=fps,
            cfg=cfg,
            R_w2c=R_w2c,
        )
        log.info(
            "Inter-person 3D collision pass: ran=%s (max_pen %.1f -> %.1f mm)",
            coll_diag["ran"],
            coll_diag["max_pen_before_mm"],
            coll_diag["max_pen_after_mm"],
        )
    else:
        coll_diag = {"ran": False, "max_pen_before_mm": 0.0, "max_pen_after_mm": 0.0, "colliding_frames_before": 0, "colliding_frames_after": 0}

    # 6. Stage C dedicated hand & wrist polish per person + final matched incam/global mesh evaluation
    cfg_c = OptimizerConfig(**{**cfg.__dict__, "iters_stage1": 0, "iters_stage2": 0})
    final_opt_list: list[dict[str, np.ndarray]] = []
    final_contacts_list: list[ContactAnalysis] = []
    for i in range(N):
        log.info("Optimizing Stage C (hand & wrist polish): person %d/%d", i + 1, N)
        opt_f, _, ca_f = optimize_sequence(
            mhr_model=mhr_model,
            sam_init=sam_inits[i],
            kp2d_mhr70=kp2d_list[i],
            flip_err=flip_err_list[i],
            boxes=boxes_list[i],
            K_fullimg=K_fullimg,
            fps=fps,
            cfg=cfg_c,
            R_w2c=R_w2c,
            visual_roll_rad=visual_roll_rad,
            visual_roll_conf=visual_roll_conf,
            shoe_flow_px=shoe_flow_px_list[i],
            shoe_flow_valid=shoe_flow_valid_list[i],
            scene_up_cam=scene_up_cam,
            scene_up_conf=scene_up_conf,
            valid_mask=valid_masks[i],
            occ_weight=occ_weights[i],
            fixed_floor_cal=shared_floor,
            warm_start=stage_b_list[i],
        )
        final_opt_list.append(opt_f)
        final_contacts_list.append(ca_f)

    return final_opt_list, shared_floor, final_contacts_list, coll_diag
