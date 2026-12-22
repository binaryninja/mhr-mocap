"""ExMR-compatible exporters: results.pt, results.npz, <name>_amass.npz, and <name>.bvh."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from mhr_mocap.mapping import JOINT_NAMES_76, SMPLX_55_PARENTS

# Y-up -> Z-up (+90 deg about X), matching ExMR's AMASS convention
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
AMASS_NUM_BETAS = 16

# Gimbal-safe intrinsic Euler orders matching ExMR's BVH exporter
BVH_ROTATION_ORDERS = {
    "pelvis": "YZX",
    "left_shoulder": "ZXY",
    "right_shoulder": "ZXY",
    "left_elbow": "YXZ",
    "right_elbow": "YXZ",
    "left_ankle": "XZY",
    "right_ankle": "XZY",
}

BVH_END_SITES = {
    "jaw": "nose",
    "left_eye_smplhf": "left_eye",
    "right_eye_smplhf": "right_eye",
    "left_foot": "left_big_toe",
    "right_foot": "right_big_toe",
    "left_index3": "left_index",
    "left_middle3": "left_middle",
    "left_pinky3": "left_pinky",
    "left_ring3": "left_ring",
    "left_thumb3": "left_thumb",
    "right_index3": "right_index",
    "right_middle3": "right_middle",
    "right_pinky3": "right_pinky",
    "right_ring3": "right_ring",
    "right_thumb3": "right_thumb",
}


def save_results(results: dict, output_dir: Path | str) -> None:
    """Save ExMR-compatible results.pt and flattened results.npz atomically."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Build PyTorch-friendly dict (matches ExMR's results.pt layout)
    pt_dict = {}
    flat_npz = {}
    for key, val in results.items():
        if isinstance(val, dict):
            pt_sub = {}
            for sk, sv in val.items():
                arr = np.asarray(sv)
                pt_sub[sk] = torch.from_numpy(arr.copy()) if arr.dtype.kind in "biuf" else sv
                flat_npz[f"{key}_{sk}"] = arr
            pt_dict[key] = pt_sub
        elif isinstance(val, (list, tuple)) and val and isinstance(val[0], str):
            pt_dict[key] = list(val)
            flat_npz[key] = np.asarray(val)
        else:
            arr = np.asarray(val)
            if arr.ndim == 0:
                pt_dict[key] = arr.item()
                flat_npz[key] = arr
            elif arr.dtype.kind in "biuf":
                pt_dict[key] = torch.from_numpy(arr.copy())
                flat_npz[key] = arr
            else:
                pt_dict[key] = val
                flat_npz[key] = arr

    pt_tmp = out / "results.pt.tmp"
    torch.save(pt_dict, pt_tmp)
    os.replace(pt_tmp, out / "results.pt")

    npz_tmp = out / "results.tmp.npz"
    np.savez(npz_tmp, **flat_npz)
    os.replace(npz_tmp, out / "results.npz")


def resample_motion(smplx_global: dict[str, np.ndarray], fps: float, out_fps: float) -> dict[str, np.ndarray]:
    """SLERP-resample rotations and linearly resample translation from fps -> out_fps."""
    L = len(smplx_global["transl"])
    t_in = np.arange(L, dtype=np.float64) / fps
    n = int(np.floor((L - 1) / fps * out_fps + 1e-6)) + 1
    t_out = np.minimum(np.arange(n, dtype=np.float64) / out_fps, t_in[-1])
    out = {}
    for key, val in smplx_global.items():
        v = np.asarray(val, dtype=np.float64)
        if key == "betas":
            res = np.repeat(v[:1], n, axis=0)
        elif key == "transl":
            res = np.stack([np.interp(t_out, t_in, v[:, d]) for d in range(v.shape[1])], axis=-1)
        elif L == 1:
            res = np.repeat(v, n, axis=0)
        else:
            rotvecs = v.reshape(L, -1, 3)
            res = np.stack(
                [Slerp(t_in, Rotation.from_rotvec(r))(t_out).as_rotvec() for r in rotvecs.swapaxes(0, 1)],
                axis=1,
            ).reshape(n, -1)
        out[key] = res.astype(val.dtype)
    return out


def save_amass(
    smplx_global: dict[str, np.ndarray],
    fps: float,
    path: Path | str,
    rest_pelvis_y_up: np.ndarray,
) -> None:
    """Save world-frame motion in AMASS Z-up float64 layout (<name>_amass.npz)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    L = len(smplx_global["transl"])

    R = Y_UP_TO_Z_UP
    grot_mat = Rotation.from_rotvec(smplx_global["global_orient"].astype(np.float64)).as_matrix()
    root_orient = Rotation.from_matrix(R @ grot_mat).as_rotvec()
    pelvis0 = np.asarray(rest_pelvis_y_up, dtype=np.float64)
    transl = smplx_global["transl"].astype(np.float64)
    trans = (pelvis0[None, :] + transl) @ R.T - pelvis0[None, :]

    zeros = np.zeros((L, 3), dtype=np.float64)
    pose_body = smplx_global["body_pose"].astype(np.float64)
    pose_hand = np.concatenate(
        [smplx_global["left_hand_pose"].astype(np.float64), smplx_global["right_hand_pose"].astype(np.float64)],
        axis=-1,
    )
    poses = np.concatenate([root_orient, pose_body, zeros, zeros, zeros, pose_hand], axis=-1)
    betas = np.pad(smplx_global["betas"][0].astype(np.float64), (0, AMASS_NUM_BETAS - smplx_global["betas"].shape[1]))

    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        poses=poses,
        root_orient=root_orient,
        pose_body=pose_body,
        pose_jaw=zeros,
        pose_eye=np.concatenate([zeros, zeros], axis=-1),
        pose_hand=pose_hand,
        trans=trans,
        betas=betas,
        num_betas=np.int64(AMASS_NUM_BETAS),
        gender="neutral",
        surface_model_type="smplx",
        mocap_frame_rate=float(round(fps)),
    )
    os.replace(tmp, path)


def _continuous_euler(euler: np.ndarray) -> np.ndarray:
    """Unwrap Euler angle triples (L, J, 3) in degrees so consecutive frames avoid 180/360 jumps."""
    out = euler.copy()
    joints = np.arange(euler.shape[1])
    for t in range(1, len(euler)):
        a, b, c = np.moveaxis(euler[t], -1, 0)
        cand = np.stack([euler[t], np.stack([a + 180.0, 180.0 - b, c + 180.0], axis=-1)])
        cand += 360.0 * np.round((out[t - 1] - cand) / 360.0)
        best = np.abs(cand - out[t - 1]).sum(axis=-1).argmin(axis=0)
        out[t] = cand[best, joints]
    return out


def save_bvh(
    smplx_global: dict[str, np.ndarray],
    fps: float,
    path: Path | str,
    rest_joints_76_y_up: np.ndarray,
) -> None:
    """Save 55-joint Y-up centimeter BVH animation compatible with make_loop.py & bvh_to_fbx.py."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    L = len(smplx_global["transl"])
    names = list(JOINT_NAMES_76)
    parents = list(SMPLX_55_PARENTS)
    rest_cm = np.asarray(rest_joints_76_y_up, dtype=np.float64) * 100.0
    points = {names[i]: rest_cm[i] for i in range(76)}

    children = [[c for c in range(55) if parents[c] == j] for j in range(55)]
    lines = ["HIERARCHY"]
    joint_order: list[int] = []

    def fmt_xyz(v: np.ndarray) -> str:
        return " ".join(f"{float(x):.4f}" for x in v)

    def add_joint(j: int, depth: int) -> None:
        tab = "\t" * depth
        order = BVH_ROTATION_ORDERS.get(names[j], "XYZ")
        rot_str = " ".join(f"{ax}rotation" for ax in order)
        if j == 0:
            off = np.zeros(3)
            ch = f"CHANNELS 6 Xposition Yposition Zposition {rot_str}"
        else:
            off = rest_cm[j] - rest_cm[parents[j]]
            ch = f"CHANNELS 3 {rot_str}"
        lines.append(f"{tab}{'JOINT' if j else 'ROOT'} {names[j]}")
        lines.extend([f"{tab}{{", f"{tab}\tOFFSET {fmt_xyz(off)}", f"{tab}\t{ch}"])
        joint_order.append(j)
        for c in children[j]:
            add_joint(c, depth + 1)
        if not children[j]:
            end_target = BVH_END_SITES.get(names[j])
            end_off = points[end_target] - rest_cm[j] if end_target in points else np.array([0.0, 2.0, 0.0])
            lines.extend([f"{tab}\tEnd Site", f"{tab}\t{{", f"{tab}\t\tOFFSET {fmt_xyz(end_off)}", f"{tab}\t}}"])
        lines.append(f"{tab}}}")

    add_joint(0, 0)

    zeros = np.zeros((L, 3), dtype=np.float64)
    rotvecs = np.concatenate(
        [
            smplx_global["global_orient"].astype(np.float64),
            smplx_global["body_pose"].astype(np.float64),
            zeros,
            zeros,
            zeros,
            smplx_global["left_hand_pose"].astype(np.float64),
            smplx_global["right_hand_pose"].astype(np.float64),
        ],
        axis=-1,
    ).reshape(L, 55, 3)

    euler = np.stack(
        [
            Rotation.from_rotvec(rotvecs[:, j]).as_euler(BVH_ROTATION_ORDERS.get(names[j], "XYZ"), degrees=True)
            for j in range(55)
        ],
        axis=1,
    )
    euler = _continuous_euler(euler)
    pelvis_cm = rest_cm[0][None, :] + 100.0 * smplx_global["transl"].astype(np.float64)
    motion = np.concatenate([pelvis_cm, euler[:, joint_order].reshape(L, -1)], axis=1)

    tmp = path.with_suffix(".tmp.bvh")
    with tmp.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + f"\nMOTION\nFrames: {L}\nFrame Time: {1.0 / fps:.8f}\n")
        np.savetxt(f, motion, fmt="%.4f")
    os.replace(tmp, path)
