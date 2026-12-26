"""ComfyUI video-generation control pass exporter for `mhr-mocap` (SCAIL-2, Wan-VACE, Wan-Animate, SteadyDancer).

Exports frame-accurate, temporally stable 3D conditioning videos directly from reconstructed
single-person or multi-person MHR scenes:
  - `scail2_drive.mp4` : Clean Z-buffered shaded 3D MHR mesh video (SAM3D-Body mesh driving input for SCAIL-2)
  - `scail2_mask.mp4`  : Exact pure-RGB identity mask matching ComfyUI `WanSCAILToVideo` `_extract_mask_to_28ch`
                         (DEFAULT_PALETTE: Blue, Red, Green, Magenta, Cyan, Yellow; black bg for Animation Mode,
                         white bg for Replacement Mode)
  - `depth.mp4`        : Globally normalized inverse Z-buffer depth (near=white, far=black; zero flicker)
  - `normal.mp4`       : Camera-space RGB surface normals `0.5 * (n + 1)`
  - `openpose.mp4`     : Z-sorted 3D-projected OpenPose/DWPose skeleton (body + 42-joint hands) on black
  - `person_XX_mask.mp4`: Individual binary silhouette masks for regional conditioning / Mix Mode

Can run standalone (`mhr-mocap comfyui <output_dir>`) directly from saved `results.npz` in a few seconds
on GPU without re-running perception or optimization.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from mhr_mocap.assets import Assets
from mhr_mocap.mhr_model import MHRBodyModel
from mhr_mocap.render import MULTI_MESH_COLORS, _FfmpegWriter, _projection

log = logging.getLogger("mhr_mocap.comfyui")

# Exact RGB palette from ComfyUI `comfy_extras/nodes_scail.py` (`DEFAULT_PALETTE`).
# `WanSCAILToVideo._extract_mask_to_28ch` thresholds channels at > 225/255; deviating degrades identity lock.
SCAIL2_PALETTE_RGB: tuple[tuple[int, int, int], ...] = (
    (0, 0, 255),     # 0: Blue
    (255, 0, 0),     # 1: Red
    (0, 255, 0),     # 2: Green
    (255, 0, 255),   # 3: Magenta
    (0, 255, 255),   # 4: Cyan
    (255, 255, 0),   # 5: Yellow
)
SCAIL2_COLOR_NAMES: tuple[str, ...] = ("blue", "red", "green", "magenta", "cyan", "yellow")

ALL_PASSES: tuple[str, ...] = ("scail2_drive", "scail2_mask", "depth", "normal", "openpose", "person_masks")

# OpenPose COCO-18 bone connections & standard RGB colors (matching ControlNet / DWPose)
_OPENPOSE_BODY_LIMBS: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    (1, 2, (255, 0, 0)),
    (1, 5, (255, 85, 0)),
    (2, 3, (255, 170, 0)),
    (3, 4, (255, 255, 0)),
    (5, 6, (170, 255, 0)),
    (6, 7, (85, 255, 0)),
    (1, 8, (0, 255, 0)),
    (8, 9, (0, 255, 85)),
    (9, 10, (0, 255, 170)),
    (1, 11, (0, 255, 255)),
    (11, 12, (0, 170, 255)),
    (12, 13, (0, 85, 255)),
    (1, 0, (0, 0, 255)),
    (0, 14, (85, 0, 255)),
    (14, 16, (170, 0, 255)),
    (0, 15, (255, 0, 255)),
    (15, 17, (255, 0, 170)),
)
# Mapping from OpenPose COCO-18 joint index -> MHR-70 keypoint index (index 1 = neck = 0.5*(l_sh+r_sh))
_COCO18_TO_MHR70: tuple[int | tuple[int, int], ...] = (
    0,       # 0: nose
    (5, 6),  # 1: neck (midpoint of L/R shoulder)
    6,       # 2: right shoulder
    8,       # 3: right elbow
    41,      # 4: right wrist
    5,       # 5: left shoulder
    7,       # 6: left elbow
    62,      # 7: left wrist
    10,      # 8: right hip
    12,      # 9: right knee
    14,      # 10: right ankle
    9,       # 11: left hip
    11,      # 12: left knee
    13,      # 13: left ankle
    2,       # 14: right eye
    1,       # 15: left eye
    4,       # 16: right ear
    3,       # 17: left ear
)
# Hand bones in MHR-70 indices (each finger: wrist -> MCP -> PIP -> DIP -> TIP)
_HAND_CHAINS_MHR70: tuple[tuple[tuple[int, int, int, int, int], tuple[int, int, int]], ...] = (
    # Right hand (wrist=41): thumb, index, middle, ring, pinky
    ((41, 24, 23, 22, 21), (255, 0, 0)),
    ((41, 28, 27, 26, 25), (255, 170, 0)),
    ((41, 32, 31, 30, 29), (0, 255, 0)),
    ((41, 36, 35, 34, 33), (0, 170, 255)),
    ((41, 40, 39, 38, 37), (170, 0, 255)),
    # Left hand (wrist=62): thumb, index, middle, ring, pinky
    ((62, 45, 44, 43, 42), (255, 0, 0)),
    ((62, 49, 48, 47, 46), (255, 170, 0)),
    ((62, 53, 52, 51, 50), (0, 255, 0)),
    ((62, 57, 56, 55, 54), (0, 170, 255)),
    ((62, 61, 60, 59, 58), (170, 0, 255)),
)


def _snap_dim(v: int, mult: int = 32) -> int:
    return max(mult, int(round(v / mult)) * mult)


def compute_target_resolution(
    src_w: int,
    src_h: int,
    width: int | None = None,
    height: int | None = None,
    short_side: int = 512,
    multiple: int = 32,
) -> tuple[int, int]:
    """Compute output `(W, H)` divisible by `multiple` (32 for SCAIL-2 / Wan) preserving aspect ratio."""
    if width is not None and height is not None:
        return _snap_dim(width, multiple), _snap_dim(height, multiple)
    if width is not None:
        w = _snap_dim(width, multiple)
        h = _snap_dim(int(round(w * src_h / max(1, src_w))), multiple)
        return w, h
    if height is not None:
        h = _snap_dim(height, multiple)
        w = _snap_dim(int(round(h * src_w / max(1, src_h))), multiple)
        return w, h
    if src_w <= src_h:
        w = _snap_dim(short_side, multiple)
        h = _snap_dim(int(round(w * src_h / max(1, src_w))), multiple)
    else:
        h = _snap_dim(short_side, multiple)
        w = _snap_dim(int(round(h * src_w / max(1, src_h))), multiple)
    return w, h


def _scale_K(K: np.ndarray, src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    """Scale pinhole intrinsics K from `(src_w, src_h)` to `(dst_w, dst_h)` (center-fit / aspect-matched)."""
    K_out = K.astype(np.float32).copy()
    sx = float(dst_w) / float(max(1, src_w))
    sy = float(dst_h) / float(max(1, src_h))
    # Preserve square pixels via uniform focal scale while centering principal point
    s = 0.5 * (sx + sy)
    K_out[0, 0] *= s
    K_out[1, 1] *= s
    K_out[0, 2] = (K_out[0, 2] - 0.5 * src_w) * s + 0.5 * dst_w
    K_out[1, 2] = (K_out[1, 2] - 0.5 * src_h) * s + 0.5 * dst_h
    return K_out


def sort_people_for_scail2(
    boxes_list: list[np.ndarray],
    valid_masks: list[np.ndarray],
    sort_by: str = "left_to_right",
) -> list[int]:
    """Return permutation of person indices matching ComfyUI `SCAIL2ColoredMask` ordering."""
    N = len(boxes_list)
    if N <= 1 or sort_by == "prominence":
        return list(range(N))
    keys = []
    for i in range(N):
        vm = np.asarray(valid_masks[i], dtype=bool)
        idx = np.flatnonzero(vm)
        t0 = int(idx[0]) if len(idx) > 0 else len(vm)
        b0 = boxes_list[i][t0] if len(idx) > 0 else boxes_list[i][0]
        cx = 0.5 * float(b0[0] + b0[2])
        area = max(0.0, float((b0[2] - b0[0]) * (b0[3] - b0[1])))
        if sort_by == "left_to_right":
            keys.append((t0, cx, i))
        elif sort_by == "area":
            keys.append((t0, -area, i))
        else:
            raise ValueError(f"Unknown sort_by: {sort_by!r}. Choose 'left_to_right', 'area', or 'prominence'.")
    keys.sort()
    return [k[2] for k in keys]


def render_openpose_frame(
    kps70_cam_list: list[np.ndarray],
    K: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Render a Z-sorted OpenPose/DWPose RGB frame (H, W, 3) uint8 from 3D MHR-70 camera keypoints."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if not kps70_cam_list:
        return canvas

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    stick_w = max(2, int(round(min(width, height) / 140.0)))
    hand_w = max(1, int(round(min(width, height) / 360.0)))

    # Sort people back-to-front by pelvis depth Z so foreground skeletons cleanly occlude background ones!
    order = sorted(
        range(len(kps70_cam_list)),
        key=lambda i: float(0.5 * (kps70_cam_list[i][9, 2] + kps70_cam_list[i][10, 2])),
        reverse=True,
    )

    def _proj(pt3: np.ndarray) -> tuple[int, int, float] | None:
        z = float(pt3[2])
        if not np.isfinite(pt3).all() or z < 0.2:
            return None
        u = int(round(fx * float(pt3[0]) / z + cx))
        v = int(round(fy * float(pt3[1]) / z + cy))
        return u, v, z

    for pi in order:
        k70 = kps70_cam_list[pi]
        # Extract COCO-18 3D points
        c18: list[tuple[int, int, float] | None] = []
        for spec in _COCO18_TO_MHR70:
            pt = 0.5 * (k70[spec[0]] + k70[spec[1]]) if isinstance(spec, tuple) else k70[spec]
            c18.append(_proj(pt))

        # Draw body limbs sorted back-to-front by midpoint depth
        limbs = []
        for a, b, col in _OPENPOSE_BODY_LIMBS:
            pa, pb = c18[a], c18[b]
            if pa is not None and pb is not None:
                limbs.append((0.5 * (pa[2] + pb[2]), pa, pb, col))
        limbs.sort(key=lambda x: x[0], reverse=True)
        for _, pa, pb, col in limbs:
            # Draw ellipse-like thick bone (classic OpenPose look)
            cv2.line(canvas, (pa[0], pa[1]), (pb[0], pb[1]), col, thickness=stick_w * 2, lineType=cv2.LINE_AA)
        for j_idx, pt in enumerate(c18):
            if pt is not None:
                c = _OPENPOSE_BODY_LIMBS[j_idx % len(_OPENPOSE_BODY_LIMBS)][2]
                cv2.circle(canvas, (pt[0], pt[1]), max(2, stick_w), c, -1, lineType=cv2.LINE_AA)

        # Draw 42-joint hands (both left and right)
        for chain, col in _HAND_CHAINS_MHR70:
            pts = [_proj(k70[idx]) for idx in chain]
            for a, b in zip(pts[:-1], pts[1:], strict=True):
                if a is not None and b is not None:
                    cv2.line(canvas, (a[0], a[1]), (b[0], b[1]), col, thickness=hand_w, lineType=cv2.LINE_AA)
            for p in pts[1:]:
                if p is not None:
                    cv2.circle(canvas, (p[0], p[1]), max(1, hand_w), (255, 255, 255), -1, lineType=cv2.LINE_AA)

    return canvas


class _ComfyPassRenderer:
    """Single-pass GPU nvdiffrast renderer for SCAIL-2 drive, exact pure-RGB mask, depth, and normal."""

    def __init__(self, width: int, height: int, K: np.ndarray, faces: torch.Tensor, device: str = "cuda"):
        try:
            import nvdiffrast.torch as dr
        except ImportError as exc:
            raise ImportError(
                "GPU mesh passes (scail2_drive, scail2_mask, depth, normal, person_masks) require `nvdiffrast`. "
                "Install it with `pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git` "
                "(NVIDIA Source Code License, non-commercial), or pass `--passes openpose` for CPU-only OpenPose."
            ) from exc

        self.dr = dr
        self.width, self.height = width, height
        self.faces = faces.to(device, torch.int32).contiguous()
        self.proj = _projection(K, width, height).to(device)
        self.light = torch.tensor((0.0, -2.0, -10.0), dtype=torch.float32, device=device)
        self.ctx = dr.RasterizeCudaContext(device=device)
        self.device = device

    @torch.no_grad()
    def render_frame(
        self,
        verts_list: list[torch.Tensor],
        person_slots: list[int],
        z_near: float,
        z_far: float,
        need_drive: bool = True,
        need_mask: bool = True,
        need_depth: bool = True,
        need_normal: bool = True,
        need_person_masks: bool = False,
        total_people: int = 1,
        replacement_mode: bool = False,
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        bg_mask_val = 255 if replacement_mode else 0

        if not verts_list:
            if need_drive:
                out["scail2_drive"] = np.full((self.height, self.width, 3), 24, dtype=np.uint8)
            if need_mask:
                out["scail2_mask"] = np.full((self.height, self.width, 3), bg_mask_val, dtype=np.uint8)
            if need_depth:
                out["depth"] = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            if need_normal:
                out["normal"] = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            if need_person_masks:
                for p in range(total_people):
                    out[f"person_{p:02d}_mask"] = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            return out

        nv = verts_list[0].shape[0]
        v_cat = torch.cat(verts_list, dim=0)
        if len(verts_list) == 1:
            f_cat = self.faces
        else:
            f_cat = torch.cat([self.faces + (k * nv) for k in range(len(verts_list))], dim=0).contiguous()

        clip = torch.cat([v_cat, torch.ones_like(v_cat[:, :1])], dim=-1) @ self.proj.T
        rast, _ = self.dr.rasterize(self.ctx, clip[None].contiguous(), f_cat, (self.height, self.width))
        tri_id = rast[0, ..., 3]  # (H, W) int-valued float: 0=bg, 1..F_total=triangle index
        fg = tri_id > 0

        # Exact per-pixel owner slot (no interpolation blur across person boundaries -> pure crisp mask edges!)
        n_faces_one = int(self.faces.shape[0])
        owner_local = ((tri_id.long() - 1) // n_faces_one).clamp(0, len(verts_list) - 1)
        slot_lut = torch.tensor(person_slots, device=self.device, dtype=torch.long)
        owner_slot = slot_lut[owner_local]  # (H, W) in 0..total_people-1

        if need_mask:
            pal = torch.tensor(
                [SCAIL2_PALETTE_RGB[i % len(SCAIL2_PALETTE_RGB)] for i in range(max(total_people, 1))],
                device=self.device,
                dtype=torch.uint8,
            )
            bg = torch.full((self.height, self.width, 3), bg_mask_val, dtype=torch.uint8, device=self.device)
            mask_rgb = torch.where(fg.unsqueeze(-1), pal[owner_slot], bg)
            out["scail2_mask"] = mask_rgb.cpu().numpy()

        if need_person_masks:
            for p in range(total_people):
                pm = ((owner_slot == p) & fg).to(torch.uint8) * 255
                out[f"person_{p:02d}_mask"] = pm.unsqueeze(-1).expand(-1, -1, 3).cpu().numpy()

        if need_drive or need_depth or need_normal:
            fl = f_cat.long()
            tri = v_cat[fl]
            fn = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normals = torch.zeros_like(v_cat).index_add_(0, fl.flatten(), fn.repeat_interleave(3, dim=0))
            attrs = torch.cat([v_cat, normals], dim=-1)[None].contiguous()
            pix, _ = self.dr.interpolate(attrs, rast, f_cat)
            pts = pix[0, ..., :3]
            nrm = F.normalize(pix[0, ..., 3:6], dim=-1, eps=1e-6)

            if need_drive:
                # Shaded distinct-color 3D MHR meshes on clean neutral dark studio background (zero background clutter!)
                drive_pal = torch.tensor(
                    [MULTI_MESH_COLORS[i % len(MULTI_MESH_COLORS)] for i in range(max(total_people, 1))],
                    device=self.device,
                    dtype=torch.float32,
                )
                col = drive_pal[owner_slot]
                to_l = F.normalize(self.light - pts, dim=-1, eps=1e-6)
                cos = (nrm * to_l).sum(dim=-1, keepdim=True).clamp(min=0.0)
                shaded = ((0.48 + 0.36 * cos) * col + 0.16).clamp(0.0, 1.0) * 255.0
                bg_d = torch.full((self.height, self.width, 3), 24, dtype=torch.uint8, device=self.device)
                out["scail2_drive"] = torch.where(fg.unsqueeze(-1), shaded.to(torch.uint8), bg_d).cpu().numpy()

            if need_depth:
                # Globally normalized inverse depth: near=255 (white), far=32 (dark gray), bg=0 (black)
                z = pts[..., 2].clamp(min=0.1)
                inv_z = 1.0 / z
                inv_near = 1.0 / max(0.1, z_near)
                inv_far = 1.0 / max(z_near + 0.2, z_far)
                d_norm = ((inv_z - inv_far) / max(1e-6, inv_near - inv_far)).clamp(0.0, 1.0)
                d_u8 = torch.where(fg, (32.0 + 223.0 * d_norm).clamp(0, 255).to(torch.uint8), torch.zeros_like(fg, dtype=torch.uint8))
                out["depth"] = d_u8.unsqueeze(-1).expand(-1, -1, 3).cpu().numpy()

            if need_normal:
                # Camera-space normals in OpenGL/ControlNet convention (+X right, +Y up, +Z toward cam)
                n_vis = torch.stack([nrm[..., 0], -nrm[..., 1], -nrm[..., 2]], dim=-1)
                n_u8 = ((0.5 * (n_vis + 1.0)).clamp(0.0, 1.0) * 255.0).to(torch.uint8)
                bg_n = torch.zeros_like(n_u8)
                out["normal"] = torch.where(fg.unsqueeze(-1), n_u8, bg_n).cpu().numpy()

        return out


def _load_scene_from_run_dir(
    run_dir: Path,
    assets: Assets,
    device: str = "cuda",
    need_verts: bool = True,
) -> dict:
    """Re-evaluate MHR camera-space vertices & keypoints directly from a completed `mhr-mocap` output dir."""
    run_dir = Path(run_dir).expanduser().resolve()
    run_json = run_dir / "run.json"
    if not run_json.is_file():
        raise FileNotFoundError(f"Not a completed mhr-mocap output directory (missing run.json): {run_dir}")
    meta = json.loads(run_json.read_text(encoding="utf-8"))
    src_w, src_h = int(meta["size"][0]), int(meta["size"][1])
    fps = float(meta["fps"])
    stem = Path(meta["video"]).stem

    person_npz_paths: list[Path] = []
    if (run_dir / "scene.json").is_file():
        sc = json.loads((run_dir / "scene.json").read_text(encoding="utf-8"))
        for p in sc["people"]:
            person_npz_paths.append(run_dir / p["results_npz"])
    elif (run_dir / "results.npz").is_file():
        person_npz_paths.append(run_dir / "results.npz")
    else:
        raise FileNotFoundError(f"No results.npz or scene.json found under {run_dir}")

    mhr = MHRBodyModel(assets.sam_3d_body, sam3db_repo=assets.sam3db_repo, device=device)
    verts_cam_list: list[np.ndarray] = []
    kps70_cam_list: list[np.ndarray] = []
    boxes_list: list[np.ndarray] = []
    valid_masks: list[np.ndarray] = []
    K0 = None

    with torch.no_grad():
        for p_path in person_npz_paths:
            d = np.load(p_path, allow_pickle=True)
            if K0 is None:
                K0 = d["K_fullimg"][0].astype(np.float32)
            T = len(d["mhr_global_rot"])
            vm = d["valid_mask"].astype(bool) if "valid_mask" in d else np.ones(T, dtype=bool)
            boxes_list.append(d["bbx_xyxy"].astype(np.float32))
            valid_masks.append(vm)

            sh_t = torch.from_numpy(d["mhr_shape"].astype(np.float32)).to(device)
            sc_t = torch.from_numpy(d["mhr_scale"].astype(np.float32)).to(device)
            v_chunks, k_chunks = [], []
            for s in range(0, T, 128):
                e = min(T, s + 128)
                out = mhr(
                    torch.from_numpy(d["mhr_global_rot"][s:e].astype(np.float32)).to(device),
                    torch.from_numpy(d["mhr_body_pose"][s:e].astype(np.float32)).to(device),
                    torch.from_numpy(d["mhr_hand_pose"][s:e].astype(np.float32)).to(device),
                    sc_t,
                    sh_t,
                    cam_t=torch.from_numpy(d["mhr_cam_t"][s:e].astype(np.float32)).to(device),
                    apply_correctives=need_verts,
                    camera_frame=True,
                    return_verts=need_verts,
                    return_jrots=False,
                )
                if need_verts:
                    v_chunks.append(out["verts"].cpu().numpy().astype(np.float32))
                k_chunks.append(out["kps70"].cpu().numpy().astype(np.float32))
            if need_verts:
                verts_cam_list.append(np.concatenate(v_chunks, axis=0))
            kps70_cam_list.append(np.concatenate(k_chunks, axis=0))

    faces = mhr.faces.detach().cpu()
    del mhr
    assert K0 is not None
    return {
        "stem": stem,
        "src_w": src_w,
        "src_h": src_h,
        "fps": fps,
        "K0": K0,
        "faces": faces,
        "verts_cam_list": verts_cam_list,
        "kps70_cam_list": kps70_cam_list,
        "boxes_list": boxes_list,
        "valid_masks": valid_masks,
    }


@torch.no_grad()
def export_comfyui_passes(
    run_dir: Path | str,
    output_dir: Path | str | None = None,
    assets: Assets | None = None,
    width: int | None = None,
    height: int | None = None,
    short_side: int = 512,
    passes: tuple[str, ...] = ALL_PASSES,
    sort_by: str = "left_to_right",
    replacement_mode: bool = False,
    device: str = "cuda",
) -> dict:
    """Export ComfyUI-ready SCAIL-2 / Wan-VACE / Wan-Animate conditioning videos from a completed run."""
    run_path = Path(run_dir).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve() if output_dir else (run_path / "comfyui")
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = assets or Assets()

    pass_set = set(passes)
    need_gpu = bool(pass_set & {"scail2_drive", "scail2_mask", "depth", "normal", "person_masks"})
    scene = _load_scene_from_run_dir(run_path, assets=assets, device=device, need_verts=need_gpu)
    stem = scene["stem"]
    src_w, src_h, fps = scene["src_w"], scene["src_h"], scene["fps"]
    dst_w, dst_h = compute_target_resolution(src_w, src_h, width=width, height=height, short_side=short_side, multiple=32)
    K_dst = _scale_K(scene["K0"], src_w, src_h, dst_w, dst_h)

    # Order people consistently with ComfyUI `SCAIL2ColoredMask` (`left_to_right` by default!)
    order = sort_people_for_scail2(scene["boxes_list"], scene["valid_masks"], sort_by=sort_by)
    verts_ordered = [scene["verts_cam_list"][i] for i in order] if need_gpu else []
    kps_ordered = [scene["kps70_cam_list"][i] for i in order]
    vms_ordered = [scene["valid_masks"][i] for i in order]
    N = len(kps_ordered)
    T = len(kps_ordered[0])

    # Compute global depth bounds across all valid frames & people (prevents frame-to-frame depth flicker!)
    if need_gpu:
        z_vals = []
        for v, vm in zip(verts_ordered, vms_ordered, strict=True):
            sel = v[vm] if vm.any() else v
            z_vals.append(sel[..., 2].ravel())
        all_z = np.concatenate(z_vals)
        z_near = max(0.3, float(np.percentile(all_z, 1)) - 0.15)
        z_far = max(z_near + 0.5, float(np.percentile(all_z, 99)) + 0.35)
    else:
        z_near, z_far = 0.5, 10.0

    gpu_r = _ComfyPassRenderer(dst_w, dst_h, K_dst, scene["faces"], device=device) if need_gpu else None

    out_files: dict[str, Path] = {}
    writers: dict[str, _FfmpegWriter] = {}
    for p_name in ("scail2_drive", "scail2_mask", "depth", "normal", "openpose"):
        if p_name in pass_set:
            fp = out_dir / f"{stem}_{p_name}.mp4"
            out_files[p_name] = fp
            writers[p_name] = _FfmpegWriter(fp, dst_w, dst_h, fps)
    if "person_masks" in pass_set:
        for slot in range(N):
            key = f"person_{slot:02d}_mask"
            fp = out_dir / f"{stem}_{key}.mp4"
            out_files[key] = fp
            writers[key] = _FfmpegWriter(fp, dst_w, dst_h, fps)

    succeeded = False
    try:
        for t in tqdm(range(T), desc=f"Exporting ComfyUI passes ({dst_w}x{dst_h}, {N}p)", unit="frame"):
            active_slots = [slot for slot in range(N) if vms_ordered[slot][t]]
            if gpu_r is not None:
                v_t = [torch.from_numpy(verts_ordered[slot][t]).to(device) for slot in active_slots]
                rendered = gpu_r.render_frame(
                    verts_list=v_t,
                    person_slots=active_slots,
                    z_near=z_near,
                    z_far=z_far,
                    need_drive="scail2_drive" in pass_set,
                    need_mask="scail2_mask" in pass_set,
                    need_depth="depth" in pass_set,
                    need_normal="normal" in pass_set,
                    need_person_masks="person_masks" in pass_set,
                    total_people=N,
                    replacement_mode=replacement_mode,
                )
                for k, frame_rgb in rendered.items():
                    if k in writers:
                        writers[k].write(frame_rgb)
            if "openpose" in pass_set:
                k_t = [kps_ordered[slot][t] for slot in active_slots]
                op_rgb = render_openpose_frame(k_t, K_dst, dst_w, dst_h)
                writers["openpose"].write(op_rgb)
        succeeded = True
    finally:
        for w in writers.values():
            w.close(commit=succeeded)

    manifest = {
        "schema_version": 1,
        "source_run_dir": str(run_path),
        "width": dst_w,
        "height": dst_h,
        "fps": fps,
        "frames": T,
        "num_people": N,
        "sort_by": sort_by,
        "replacement_mode": replacement_mode,
        "scail2_mask_bg": "white" if replacement_mode else "black",
        "depth_range_m": [round(z_near, 3), round(z_far, 3)],
        "identities": [
            {
                "slot": slot,
                "source_person_id": int(order[slot]),
                "scail2_color_name": SCAIL2_COLOR_NAMES[slot % len(SCAIL2_COLOR_NAMES)],
                "scail2_color_rgb": list(SCAIL2_PALETTE_RGB[slot % len(SCAIL2_PALETTE_RGB)]),
                "valid_frames": int(vms_ordered[slot].sum()),
            }
            for slot in range(N)
        ],
        "files": {k: p.name for k, p in out_files.items()},
    }
    tmp = out_dir / "comfyui_manifest.tmp.json"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_dir / "comfyui_manifest.json")
    log.info("Exported %d ComfyUI passes (%dx%d, %df) -> %s", len(out_files), dst_w, dst_h, T, out_dir)
    return manifest
