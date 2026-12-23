"""Lightweight differentiable PyTorch wrapper around Meta's MHR (Momentum Human Rig).

Loads mhr_model.pt and the MHRHead parameter tables directly from SAM 3D Body's checkpoint
WITHOUT instantiating the DINOv3 backbone, enabling fast whole-sequence GPU optimization
and mesh/joint export with minimal VRAM (~250 MB) and zero SMPL-X/MANO dependencies.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mhr_mocap.assets import resolve_sam3db_repo


class MHRBodyModel(nn.Module):
    """Differentiable MHR forward kinematics, 18,439-vertex skinning, 70/308 keypoints,
    foot sole vertex masks, and 198 built-in anatomical parameter limits."""

    def __init__(
        self,
        sam_ckpt_dir: Path | str,
        sam3db_repo: Path | None = None,
        device: str = "cuda",
    ):
        super().__init__()
        repo = resolve_sam3db_repo(sam3db_repo)
        if repo is not None and str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from sam_3d_body.models.modules.mhr_utils import compact_cont_to_model_params_hand

        self._hand_cont_to_params = compact_cont_to_model_params_hand
        ckpt_dir = Path(sam_ckpt_dir)
        mhr_path = ckpt_dir / "assets" / "mhr_model.pt"
        ckpt_path = ckpt_dir / "model.ckpt"

        self.mhr = torch.jit.load(str(mhr_path), map_location=device)
        for p in self.mhr.parameters():
            p.requires_grad = False

        # Extract only the small MHR head buffers from model.ckpt (no backbone needed!)
        # Cache the ~12 MB extracted buffers in ~/.cache/mhr_mocap keyed by (path, size, mtime)
        # so warm runs skip re-reading the 2.1 GB SAM 3D Body zip checkpoint (~8.0s -> ~0.1s!).
        needed = (
            "scale_mean",
            "scale_comps",
            "faces",
            "hand_pose_mean",
            "hand_pose_comps",
            "hand_joint_idxs_left",
            "hand_joint_idxs_right",
            "keypoint_mapping",
        )
        buffers: dict[str, torch.Tensor] | None = None
        buf_cache_path: Path | None = None
        try:
            st = ckpt_path.stat()
            sig = hashlib.sha1(
                f"{ckpt_path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()
            ).hexdigest()[:16]
            cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mhr_mocap"
            buf_cache_path = cache_dir / f"mhr_head_buffers_{sig}.pt"
            if buf_cache_path.is_file():
                cached = torch.load(str(buf_cache_path), map_location="cpu", weights_only=True)
                if isinstance(cached, dict) and all(k in cached for k in needed):
                    buffers = cached
        except Exception:
            buffers = None
            buf_cache_path = None

        if buffers is None:
            raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            sd = raw["state_dict"] if "state_dict" in raw else raw
            prefix = "head_pose."
            buffers = {}
            for name in needed:
                key = prefix + name
                if key not in sd:
                    raise KeyError(f"Expected buffer {key} in {ckpt_path}")
                val = sd[key].detach().clone()
                if name == "hand_pose_comps":
                    # SAM 3D Body overwrites hand_pose_comps to identity after loading (see sam3d_body.py)
                    val = torch.eye(54, dtype=val.dtype)
                buffers[name] = val
            del raw, sd
            if buf_cache_path is not None:
                try:
                    buf_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = buf_cache_path.with_suffix(".tmp.pt")
                    torch.save(buffers, str(tmp))
                    os.replace(tmp, buf_cache_path)
                except Exception:
                    pass

        for name in needed:
            self.register_buffer(name, buffers[name], persistent=False)

        # Precompute sparse 70-keypoint regressor (rows 0..69 of 308)
        self.register_buffer("kp70_mapping", self.keypoint_mapping[:70].clone(), persistent=False)

        # Joint metadata from TorchScript MHR skeleton
        skel = self.mhr.character_torch.skeleton
        self.joint_names: list[str] = list(skel.joint_names)
        self.joint_parents: list[int] = [int(x) for x in skel.joint_parents.tolist()]

        # Anatomical parameter limits (198 min/max constraints in MHR parameter space)
        pl = self.mhr.character_torch.parameter_limits
        self.register_buffer("limit_idx", pl.minmax_parameter_index.long().clone(), persistent=False)
        self.register_buffer("limit_min", pl.minmax_min.float().clone(), persistent=False)
        self.register_buffer("limit_max", pl.minmax_max.float().clone(), persistent=False)
        self.register_buffer("limit_weight", pl.minmax_weight.float().clone(), persistent=False)

        # Identify exact left/right foot mesh vertices and heel/forefoot sole patches from LBS weights
        self._init_foot_sole_indices()
        self.to(device)

    def _init_foot_sole_indices(self) -> None:
        ct = self.mhr.character_torch
        lbs = ct.linear_blend_skinning
        v_idx = lbs.vert_indices_flattened.detach().cpu().numpy()
        j_idx = lbs.skin_indices_flattened.detach().cpu().numpy()
        w_val = lbs.skin_weights_flattened.detach().cpu().numpy()
        rest_v = ct.mesh.rest_vertices.detach().cpu().numpy() / 100.0
        n_verts = len(rest_v)

        best_w = np.zeros(n_verts, dtype=np.float32)
        best_j = np.zeros(n_verts, dtype=np.int64)
        for vi, ji, w in zip(v_idx, j_idx, w_val, strict=True):
            if w > best_w[vi]:
                best_w[vi] = w
                best_j[vi] = ji

        for side, pfx in (("left", "l_"), ("right", "r_")):
            f_joints = [
                i
                for i, n in enumerate(self.joint_names)
                if n.startswith(pfx)
                and any(tok in n for tok in ("foot", "talocrural", "subtalar", "transversetarsal", "ball"))
            ]
            f_verts = np.flatnonzero(np.isin(best_j, f_joints))
            rv = rest_v[f_verts]
            y_min = rv[:, 1].min()
            sole = f_verts[rv[:, 1] < y_min + 0.015]
            sole_z = rest_v[sole, 2]
            heel = sole[sole_z < 0.01]
            fore = sole[sole_z >= 0.01]
            self.register_buffer(f"{side}_foot_verts", torch.from_numpy(f_verts).long(), persistent=False)
            self.register_buffer(f"{side}_sole_verts", torch.from_numpy(sole).long(), persistent=False)
            self.register_buffer(f"{side}_heel_verts", torch.from_numpy(heel).long(), persistent=False)
            self.register_buffer(f"{side}_fore_verts", torch.from_numpy(fore).long(), persistent=False)

    def assemble_model_params(
        self,
        global_rot: torch.Tensor,
        body_pose: torch.Tensor,
        hand_pose: torch.Tensor,
        scale: torch.Tensor,
        global_trans: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build the 204-D MHR model_parameters vector differentiably."""
        B = global_rot.shape[0]
        if global_trans is None:
            global_trans = torch.zeros((B, 3), device=global_rot.device, dtype=global_rot.dtype)
        if scale.ndim == 1:
            scale = scale[None].expand(B, -1)
        scales = self.scale_mean[None, :] + scale @ self.scale_comps  # (B, 68)
        full_pose = torch.cat([global_trans * 10.0, global_rot, body_pose[..., :130]], dim=1)  # (B, 136)

        lh_c, rh_c = torch.split(hand_pose, [54, 54], dim=1)
        lh_p = self._hand_cont_to_params(self.hand_pose_mean + lh_c @ self.hand_pose_comps)
        rh_p = self._hand_cont_to_params(self.hand_pose_mean + rh_c @ self.hand_pose_comps)
        full_pose = full_pose.clone()
        full_pose[:, self.hand_joint_idxs_left] = lh_p
        full_pose[:, self.hand_joint_idxs_right] = rh_p
        return torch.cat([full_pose, scales], dim=1)  # (B, 204)

    def forward(
        self,
        global_rot: torch.Tensor,
        body_pose: torch.Tensor,
        hand_pose: torch.Tensor,
        scale: torch.Tensor,
        shape: torch.Tensor,
        cam_t: torch.Tensor | None = None,
        apply_correctives: bool = False,
        camera_frame: bool = True,
        return_verts: bool = True,
        return_jrots: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run differentiable MHR forward pass.

        Args:
            global_rot: (B, 3) ZYX Euler root rotation
            body_pose: (B, 130) body pose angles
            hand_pose: (B, 108) left+right continuous hand pose
            scale: (B, 28) or (1, 28) skeleton scale coefficients
            shape: (B, 45) or (1, 45) identity shape coefficients
            cam_t: optional (B, 3) camera-frame translation added after camera_frame flip
            apply_correctives: True for final mesh/export; False is faster during optimization
            camera_frame: if True, applies diag(1, -1, -1) to convert MHR Y-up to OpenCV Y-down
        """
        B = global_rot.shape[0]
        if shape.ndim == 1:
            shape = shape[None].expand(B, -1)
        elif shape.shape[0] == 1 and B > 1:
            shape = shape.expand(B, -1)
        if scale.ndim == 1:
            scale = scale[None].expand(B, -1)
        elif scale.shape[0] == 1 and B > 1:
            scale = scale.expand(B, -1)

        model_params = self.assemble_model_params(global_rot, body_pose, hand_pose, scale)
        expr = torch.zeros((B, 72), device=global_rot.device, dtype=global_rot.dtype)

        verts, skel = self.mhr(shape, model_params, expr, apply_correctives)
        jcoords, jquats, _ = torch.split(skel, [3, 4, 1], dim=2)
        verts = verts / 100.0
        jcoords = jcoords / 100.0

        # Regress 70 MHR keypoints from skinned verts + 127 skeleton joints
        vj = torch.cat([verts, jcoords], dim=1)  # (B, 18439 + 127, 3)
        kps70 = torch.einsum("kv,bvc->bkc", self.kp70_mapping, vj)

        if camera_frame:
            flip = torch.tensor([1.0, -1.0, -1.0], device=verts.device, dtype=verts.dtype)
            verts = verts * flip
            jcoords = jcoords * flip
            kps70 = kps70 * flip
            if cam_t is not None:
                verts = verts + cam_t[:, None, :]
                jcoords = jcoords + cam_t[:, None, :]
                kps70 = kps70 + cam_t[:, None, :]

        out = {
            "kps70": kps70,
            "jcoords": jcoords,
            "model_params": model_params,
        }
        if return_verts:
            out["verts"] = verts
        if return_jrots:
            jrots = unitquat_xyzw_to_rotmat(jquats)  # (B, 127, 3, 3) in MHR native Y-up frame
            out["jrots_native"] = jrots
        return out

    def limit_loss(self, model_params: torch.Tensor) -> torch.Tensor:
        """Differentiable penalty for exceeding MHR's 198 anatomical joint parameter limits."""
        vals = model_params[:, self.limit_idx]
        below = F.relu(self.limit_min[None, :] - vals)
        above = F.relu(vals - self.limit_max[None, :])
        return ((below.square() + above.square()) * self.limit_weight[None, :]).mean()

    @torch.no_grad()
    def rest_pose(self, scale: torch.Tensor, shape: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute native Y-up rest pose (zero angles) joints, keypoints, rotations, and verts."""
        dev = self.scale_mean.device
        sc = scale.to(dev).reshape(1, -1)
        sh = shape.to(dev).reshape(1, -1)
        z_rot = torch.zeros((1, 3), device=dev)
        z_body = torch.zeros((1, 130), device=dev)
        z_hand = torch.zeros((1, 108), device=dev)
        return self.forward(
            z_rot,
            z_body,
            z_hand,
            sc,
            sh,
            apply_correctives=True,
            camera_frame=False,
            return_verts=True,
            return_jrots=True,
        )


def rot6d_to_rotmat(r6: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt 6D rotation -> (..., 3, 3) SO(3) rotation matrix."""
    x = F.normalize(r6[..., :3], dim=-1, eps=1e-6)
    z = F.normalize(torch.cross(x, r6[..., 3:], dim=-1), dim=-1, eps=1e-6)
    y = torch.cross(z, x, dim=-1)
    return torch.stack([x, y, z], dim=-1)


def rotmat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def unitquat_xyzw_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion [x, y, z, w] (roma/MHR convention) -> (..., 3, 3) rotation matrix."""
    q = F.normalize(q, dim=-1, eps=1e-8)
    x, y, z, w = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        [
            torch.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], dim=-1),
            torch.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], dim=-1),
            torch.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], dim=-1),
        ],
        dim=-2,
    )


def zyx_euler_to_rotmat(euler: torch.Tensor) -> torch.Tensor:
    """MHR root Euler angles (ax, ay, az) -> Rz(az) @ Ry(ay) @ Rx(ax) (extrinsic 'xyz' / intrinsic 'ZYX')."""
    ax, ay, az = euler.unbind(dim=-1)
    cz, sz = torch.cos(az), torch.sin(az)
    cy, sy = torch.cos(ay), torch.sin(ay)
    cx, sx = torch.cos(ax), torch.sin(ax)
    return torch.stack(
        [
            torch.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], dim=-1),
            torch.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], dim=-1),
            torch.stack([-sy, cy * sx, cy * cx], dim=-1),
        ],
        dim=-2,
    )


def rotmat_to_zyx_euler(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrix (..., 3, 3) -> MHR root Euler angles (ax, ay, az) where R = Rz(az) @ Ry(ay) @ Rx(ax)."""
    sy = (-R[..., 2, 0]).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    ay = torch.asin(sy)
    cy = torch.sqrt((1.0 - sy * sy).clamp(min=1e-12))
    ax = torch.atan2(R[..., 2, 1] / cy, R[..., 2, 2] / cy)
    az = torch.atan2(R[..., 1, 0] / cy, R[..., 0, 0] / cy)
    return torch.stack([ax, ay, az], dim=-1)


def rot6d_to_zyx_euler(r6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    R = rot6d_to_rotmat(r6)
    return rotmat_to_zyx_euler(R), R
