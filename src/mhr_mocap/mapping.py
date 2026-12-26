"""Exact mapping from MHR (127 joints + 70 keypoints) to ExMR's 76-joint & 55-joint SMPL-X schema.

Produces 100% drop-in compatible:
- joints_incam (T, 76, 3), joints_global (T, 76, 3), joints_2d (T, 76, 2), joint_names (76,)
- smplx_incam / smplx_global dicts: global_orient (T,3), body_pose (T,63), left_hand_pose (T,45),
  right_hand_pose (T,45), betas (T,10), transl (T,3)
with exact anatomical canonical orientations (Y-up, +Z forward, +X subject-left in neutral rest)
and exact consistency between camera frame and world frame!
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

# Exact ExMR / SMPL-X 76 joint names in canonical order
JOINT_NAMES_76: tuple[str, ...] = (
    # 0..21: pelvis + 21 body joints
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    # 22..24: jaw, left/right eye
    "jaw", "left_eye_smplhf", "right_eye_smplhf",
    # 25..39: left fingers (index, middle, pinky, ring, thumb) x 3
    "left_index1", "left_index2", "left_index3",
    "left_middle1", "left_middle2", "left_middle3",
    "left_pinky1", "left_pinky2", "left_pinky3",
    "left_ring1", "left_ring2", "left_ring3",
    "left_thumb1", "left_thumb2", "left_thumb3",
    # 40..54: right fingers (index, middle, pinky, ring, thumb) x 3
    "right_index1", "right_index2", "right_index3",
    "right_middle1", "right_middle2", "right_middle3",
    "right_pinky1", "right_pinky2", "right_pinky3",
    "right_ring1", "right_ring2", "right_ring3",
    "right_thumb1", "right_thumb2", "right_thumb3",
    # 55..75: 21 surface landmarks (face, toes/heels, fingertips)
    "nose", "right_eye", "left_eye", "right_ear", "left_ear",
    "left_big_toe", "left_small_toe", "left_heel",
    "right_big_toe", "right_small_toe", "right_heel",
    "left_thumb", "left_index", "left_middle", "left_ring", "left_pinky",
    "right_thumb", "right_index", "right_middle", "right_ring", "right_pinky",
)

# Parent index of each of the 55 skeleton joints (exact SMPL-X kinematic tree)
SMPLX_55_PARENTS: tuple[int, ...] = (
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,  # 0..21
    15, 15, 15,  # 22..24: jaw, eyes
    20, 25, 26,  # 25..27: left index
    20, 28, 29,  # 28..30: left middle
    20, 31, 32,  # 31..33: left pinky
    20, 34, 35,  # 34..36: left ring
    20, 37, 38,  # 37..39: left thumb
    21, 40, 41,  # 40..42: right index
    21, 43, 44,  # 43..45: right middle
    21, 46, 47,  # 46..48: right pinky
    21, 49, 50,  # 49..51: right ring
    21, 52, 53,  # 52..54: right thumb
)

# Mapping from 55 SMPL-X skeleton joints -> MHR 127 joint index for POSITION
SMPLX55_TO_MHR_POS_NAME: tuple[str, ...] = (
    "root", "l_upleg", "r_upleg", "c_spine0", "l_lowleg", "r_lowleg",
    "c_spine2", "l_foot", "r_foot", "c_spine3", "l_ball", "r_ball",
    "c_neck", "l_clavicle", "r_clavicle", "c_head",
    "l_uparm", "r_uparm", "l_lowarm", "r_lowarm", "l_wrist", "r_wrist",
    "c_jaw", "l_eye", "r_eye",
    "l_index1", "l_index2", "l_index3",
    "l_middle1", "l_middle2", "l_middle3",
    "l_pinky1", "l_pinky2", "l_pinky3",
    "l_ring1", "l_ring2", "l_ring3",
    "l_thumb1", "l_thumb2", "l_thumb3",
    "r_index1", "r_index2", "r_index3",
    "r_middle1", "r_middle2", "r_middle3",
    "r_pinky1", "r_pinky2", "r_pinky3",
    "r_ring1", "r_ring2", "r_ring3",
    "r_thumb1", "r_thumb2", "r_thumb3",
)

# Mapping for ORIENTATION: identical except left/right ankle uses l_transversetarsal / r_transversetarsal
# so the full 3-DOF ankle rotation (talocrural pitch + subtalar roll + transversetarsal twist) is captured!
SMPLX55_TO_MHR_ROT_NAME: tuple[str, ...] = tuple(
    "l_transversetarsal" if n == "l_foot" else ("r_transversetarsal" if n == "r_foot" else n)
    for n in SMPLX55_TO_MHR_POS_NAME
)

# Mapping from the 21 surface landmarks (indices 55..75) -> MHR-70 keypoint indices
SURFACE21_TO_MHR70_IDX: tuple[int, ...] = (
    0, 2, 1, 4, 3,  # nose, right_eye, left_eye, right_ear, left_ear
    15, 16, 17,  # left_big_toe, left_small_toe, left_heel
    18, 19, 20,  # right_big_toe, right_small_toe, right_heel
    42, 46, 50, 54, 58,  # left_thumb..pinky tips
    21, 25, 29, 33, 37,  # right_thumb..pinky tips
)

_R_FLIP = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


def _mat_to_rotvec(R: np.ndarray) -> np.ndarray:
    shape = R.shape[:-2]
    rv = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec()
    return rv.reshape(*shape, 3).astype(np.float32)


def extract_76_joints(
    jcoords: np.ndarray,
    kps70: np.ndarray,
    mhr_joint_names: list[str],
    use_skel_pivots: bool = False,
) -> np.ndarray:
    """Assemble (T, 76, 3) joints in exact ExMR joint_names order from MHR jcoords & kps70.

    By default (`use_skel_pivots=False`), uses MHR-70's anatomical elbow centers (`kps70[:, 7:9]`)
    for `left_elbow`/`right_elbow` (indices 18/19) to eliminate the ~15 mm lateral offset of MHR's
    internal `l_lowarm`/`r_lowarm` skeletal pivot. Pass `use_skel_pivots=True` when building the
    rest skeleton for BVH export so forward kinematics preserves exact `< 0.5 mm` skeletal parity.
    """
    name_to_idx = {n: i for i, n in enumerate(mhr_joint_names)}
    pos_idx = [name_to_idx[n] for n in SMPLX55_TO_MHR_POS_NAME]
    skel55 = jcoords[:, pos_idx].copy()  # (T, 55, 3)
    if not use_skel_pivots:
        skel55[:, 18] = kps70[:, 7]  # left_elbow anatomical center
        skel55[:, 19] = kps70[:, 8]  # right_elbow anatomical center
    surf21 = kps70[:, list(SURFACE21_TO_MHR70_IDX)]  # (T, 21, 3)
    return np.concatenate([skel55, surf21], axis=1).astype(np.float32)


def project_joints_2d(joints_incam: np.ndarray, K_fullimg: np.ndarray) -> np.ndarray:
    """Exact pinhole projection of (T, J, 3) camera-frame joints -> (T, J, 2) pixels."""
    uvz = np.einsum("tij,tkj->tki", K_fullimg.astype(np.float64), joints_incam.astype(np.float64))
    z = np.where(np.abs(uvz[..., 2:3]) < 1e-6, 1e-6, uvz[..., 2:3])
    return (uvz[..., :2] / z).astype(np.float32)


def extract_canonical_smplx_params(
    jrots_native: np.ndarray,
    rest_jrots_native: np.ndarray,
    jcoords_cam: np.ndarray,
    jcoords_world: np.ndarray,
    rest_jcoords_native: np.ndarray,
    R_c2w: np.ndarray,
    mhr_joint_names: list[str],
    shape_mhr: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute canonical ExMR/SMPL-X-compatible parameter dicts (incam and global).

    Canonical joint global rotation:
      R_canon_native[t, j] = R_mhr_native[t, j] @ R_mhr_rest_native[j]^T
      R_canon_cam[t, j]    = diag(1, -1, -1) @ R_canon_native[t, j]
      R_canon_world[t, j]  = R_c2w[t] @ R_canon_cam[t, j]

    Properties guaranteed:
    - At rest pose, all local rotations = identity (axis-angle = 0).
    - Parent-relative body_pose and hand_pose are identical in incam and global.
    - (R_incam_pelvis @ R_global_pelvis.T) @ [0, 1, 0] == world_up_in_camera_frame EXACTLY!
    - Forward kinematics with MHR rest bone offsets reproduces 3D orientations accurately.
    """
    T = len(jrots_native)
    name_to_idx = {n: i for i, n in enumerate(mhr_joint_names)}
    rot_idx = [name_to_idx[n] for n in SMPLX55_TO_MHR_ROT_NAME]

    R_posed = jrots_native[:, rot_idx].astype(np.float64)  # (T, 55, 3, 3)
    R_rest = rest_jrots_native[rot_idx].astype(np.float64)  # (55, 3, 3)

    # Rest-relative canonical global rotations in MHR native Y-up frame
    R_canon_native = np.einsum("tjab,jcb->tjac", R_posed, R_rest)  # (T, 55, 3, 3)

    # OpenCV camera frame (Y-down, Z-forward): proper SO(3) rotation diag(1, -1, -1)
    R_canon_cam = np.einsum("ab,tjbc->tjac", _R_FLIP, R_canon_native)  # (T, 55, 3, 3)

    # Gravity-aligned world frame (Y-up, facing +Z at frame 0)
    R_canon_world = np.einsum("tab,tjbc->tjac", R_c2w.astype(np.float64), R_canon_cam)

    # Parent-relative local rotations for joints 1..54 (identical in cam and world frames!)
    parents = np.array(SMPLX_55_PARENTS[1:], dtype=np.int64)
    R_parent = R_canon_native[:, parents]  # (T, 54, 3, 3)
    R_child = R_canon_native[:, 1:]  # (T, 54, 3, 3)
    R_local = np.einsum("tjba,tjbc->tjac", R_parent, R_child)  # R_parent^T @ R_child
    local_aa = _mat_to_rotvec(R_local)  # (T, 54, 3)

    body_pose = local_aa[:, :21].reshape(T, 63)  # joints 1..21
    left_hand_pose = local_aa[:, 24:39].reshape(T, 45)  # joints 25..39
    right_hand_pose = local_aa[:, 39:54].reshape(T, 45)  # joints 40..54

    global_orient_cam = _mat_to_rotvec(R_canon_cam[:, 0])  # (T, 3)
    global_orient_world = _mat_to_rotvec(R_canon_world[:, 0])  # (T, 3)

    # Root translation relative to rest-pose pelvis (matching SMPL-X convention: pelvis = J0 + transl)
    pelvis_idx = name_to_idx["root"]
    J0_native = rest_jcoords_native[pelvis_idx].astype(np.float64)
    J0_cam = _R_FLIP @ J0_native
    transl_cam = (jcoords_cam[:, pelvis_idx].astype(np.float64) - J0_cam[None, :]).astype(np.float32)
    transl_world = (jcoords_world[:, pelvis_idx].astype(np.float64) - J0_native[None, :]).astype(np.float32)

    # Zeroed SMPL-X betas: MHR's 45-D identity shape space is not compatible with SMPL-X PCA betas
    # (native MHR shape/scale parameters are preserved separately under `mhr_shape` / `mhr_scale`).
    _ = shape_mhr
    betas10 = np.zeros((T, 10), dtype=np.float32)

    smplx_incam = {
        "body_pose": body_pose,
        "betas": betas10,
        "global_orient": global_orient_cam,
        "left_hand_pose": left_hand_pose,
        "right_hand_pose": right_hand_pose,
        "transl": transl_cam,
    }
    smplx_global = {
        "body_pose": body_pose.copy(),
        "betas": betas10.copy(),
        "global_orient": global_orient_world,
        "left_hand_pose": left_hand_pose.copy(),
        "right_hand_pose": right_hand_pose.copy(),
        "transl": transl_world,
    }
    return smplx_incam, smplx_global
