"""GPU nvdiffrast MHR mesh renderer (single & Z-buffered multi-person camera overlay + world view)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from mhr_mocap.video import frame_paths

MESH_COLOR = (0.34, 0.71, 0.91)
# High-contrast, colorblind-friendly palette for multi-person scenes (person_00 matches single-person sky blue)
MULTI_MESH_COLORS: tuple[tuple[float, float, float], ...] = (
    (0.34, 0.71, 0.91),  # person_00: sky blue
    (0.93, 0.45, 0.36),  # person_01: coral terracotta
    (0.32, 0.78, 0.56),  # person_02: emerald green
    (0.95, 0.74, 0.28),  # person_03: warm amber
    (0.68, 0.52, 0.92),  # person_04: soft violet
    (0.26, 0.76, 0.78),  # person_05: teal cyan
    (0.92, 0.52, 0.74),  # person_06: rose pink
    (0.64, 0.80, 0.34),  # person_07: lime sage
)
SHADOW_BRIGHTNESS = 0.62
AMBIENT, DIFFUSE, SPECULAR = 0.50, 0.32, 0.18


def _projection(K: np.ndarray, width: int, height: int, near: float = 0.1, far: float = 1000.0) -> torch.Tensor:
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    return torch.tensor(
        [
            [2 * fx / width, 0, 2 * cx / width - 1, 0],
            [0, 2 * fy / height, 2 * cy / height - 1, 0],
            [0, 0, (far + near) / (far - near), -2 * far * near / (far - near)],
            [0, 0, 1, 0],
        ],
        dtype=torch.float32,
    )


def _checkerboard(length: float = 10.0, tile: float = 0.5, cx: float = 0.0, cz: float = 0.0):
    c0, c1 = np.array([0.82, 0.90, 0.90]), np.array([0.62, 0.72, 0.72])
    num = max(4, int(length / tile))
    rad = 0.5 * num * tile
    verts, faces, cols = [], [], []
    for i in range(num):
        for j in range(num):
            u0, v0 = j * tile - rad + cx, i * tile - rad + cz
            v = np.array([[u0, 0, v0], [u0, 0, v0 + tile], [u0 + tile, 0, v0 + tile], [u0 + tile, 0, v0]], dtype=np.float32)
            verts.append(v)
            faces.append(np.array([[0, 1, 3], [1, 2, 3]], dtype=np.int32) + 4 * (i * num + j))
            cols.append(np.repeat([c0 if (i + j) % 2 == 0 else c1], 4, axis=0).astype(np.float32))
    return np.concatenate(verts), np.concatenate(faces), np.concatenate(cols)


def _world_camera(verts_world: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, float, float, float]:
    roots = verts_world.mean(axis=1)
    cx = float(0.5 * (roots[:, 0].min() + roots[:, 0].max()))
    cz = float(0.5 * (roots[:, 2].min() + roots[:, 2].max()))
    ext = float(max(np.ptp(verts_world[..., 0]), np.ptp(verts_world[..., 2]), 2.5))
    dist = max(1.8, ext * 1.45)
    az = np.radians(-38.0)
    el = np.radians(20.0)
    target = np.array([cx, 0.9, cz], dtype=np.float32)
    pos = target + np.array([dist * np.sin(az), dist * np.tan(el), dist * np.cos(az)], dtype=np.float32)
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = torch.from_numpy(np.stack([x, y, z], axis=0))
    T = -R @ torch.from_numpy(pos)
    return R, T, ext * 2.2, cx, cz


def _world_camera_multi(
    verts_world_list: list[np.ndarray],
    valid_masks: list[np.ndarray],
) -> tuple[torch.Tensor, torch.Tensor, float, float, float]:
    """Compute a shared 3D world camera framing all active people across the full sequence."""
    xs, zs = [], []
    for vw, vm in zip(verts_world_list, valid_masks, strict=True):
        m = np.asarray(vm, dtype=bool)
        sel = vw[m] if m.any() else vw
        xs.append(sel[..., 0].ravel())
        zs.append(sel[..., 2].ravel())
    all_x = np.concatenate(xs)
    all_z = np.concatenate(zs)
    cx = float(0.5 * (all_x.min() + all_x.max()))
    cz = float(0.5 * (all_z.min() + all_z.max()))
    ext = float(max(all_x.max() - all_x.min(), all_z.max() - all_z.min(), 3.0))
    dist = max(2.2, ext * 1.35)
    az = np.radians(-34.0)
    el = np.radians(22.0)
    target = np.array([cx, 0.9, cz], dtype=np.float32)
    pos = target + np.array([dist * np.sin(az), dist * np.tan(el), dist * np.cos(az)], dtype=np.float32)
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = torch.from_numpy(np.stack([x, y, z], axis=0))
    T = -R @ torch.from_numpy(pos)
    return R, T, max(8.0, ext * 2.4), cx, cz


class _MeshRenderer:
    def __init__(self, width: int, height: int, K: np.ndarray, faces: torch.Tensor, light=(0.0, 0.0, -10.0), device="cuda"):
        import nvdiffrast.torch as dr

        self.dr = dr
        self.width, self.height = width, height
        self.faces = faces.to(device, torch.int32).contiguous()
        self.light = torch.tensor(light, dtype=torch.float32, device=device)
        self.proj = _projection(K, width, height).to(device)
        self.ctx = dr.RasterizeCudaContext(device=device)

    def _rast(self, verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
        clip = torch.cat([verts, torch.ones_like(verts[:, :1])], dim=-1) @ self.proj.T
        rast, _ = self.dr.rasterize(self.ctx, clip[None].contiguous(), faces, (self.height, self.width))
        return rast

    def coverage(self, verts: torch.Tensor) -> torch.Tensor:
        return self._rast(verts, self.faces)[0, ..., 3:] > 0

    def coverage_multi(self, verts_list: list[torch.Tensor]) -> torch.Tensor:
        if not verts_list:
            return torch.zeros((self.height, self.width, 1), dtype=torch.bool, device=self.faces.device)
        if len(verts_list) == 1:
            return self.coverage(verts_list[0])
        v_cat = torch.cat(verts_list, dim=0)
        nv = verts_list[0].shape[0]
        f_cat = torch.cat([self.faces + (k * nv) for k in range(len(verts_list))], dim=0).contiguous()
        return self._rast(v_cat, f_cat)[0, ..., 3:] > 0

    def render_ground(self, R: torch.Tensor, T: torch.Tensor, length: float, cx: float, cz: float) -> torch.Tensor:
        v, f, c = (torch.from_numpy(a).to(R.device) for a in _checkerboard(length, 0.5, cx, cz))
        rast = self._rast(v @ R.mT + T, f)
        rgb, _ = self.dr.interpolate(c[None].contiguous(), rast, f)
        rgb = ((AMBIENT * rgb[0] + SPECULAR) * 255).clamp(0, 255).to(torch.uint8)
        return torch.where(rast[0, ..., 3:] > 0, rgb, torch.full_like(rgb, 255))

    def render_mesh(
        self,
        verts: torch.Tensor,
        bg: torch.Tensor,
        color=MESH_COLOR,
        alpha: float = 0.88,
    ) -> torch.Tensor:
        return self.render_meshes_zbuf([verts], [color], bg, alpha=alpha)

    def render_meshes_zbuf(
        self,
        verts_list: list[torch.Tensor],
        colors_list: list[tuple[float, float, float]],
        bg: torch.Tensor,
        alpha: float = 0.88,
    ) -> torch.Tensor:
        """Rasterize 1..N meshes in ONE GPU Z-buffered pass for exact pixel-level cross-person occlusion."""
        if not verts_list:
            return bg
        dev = verts_list[0].device
        nv = verts_list[0].shape[0]
        v_cat = torch.cat(verts_list, dim=0)
        if len(verts_list) == 1:
            f_cat = self.faces
        else:
            f_cat = torch.cat([self.faces + (k * nv) for k in range(len(verts_list))], dim=0).contiguous()

        v_cols = torch.cat(
            [torch.tensor(c, dtype=torch.float32, device=dev).view(1, 3).expand(nv, 3) for c in colors_list],
            dim=0,
        )
        rast = self._rast(v_cat, f_cat)
        fl = f_cat.long()
        tri = v_cat[fl]
        fn = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals = torch.zeros_like(v_cat).index_add_(0, fl.flatten(), fn.repeat_interleave(3, dim=0))
        attrs = torch.cat([v_cat, normals, v_cols], dim=-1)[None].contiguous()
        pix, _ = self.dr.interpolate(attrs, rast, f_cat)
        pts = pix[0, ..., :3]
        nrm = F.normalize(pix[0, ..., 3:6], dim=-1, eps=1e-6)
        col = pix[0, ..., 6:9]
        to_l = F.normalize(self.light - pts, dim=-1, eps=1e-6)
        cos = (nrm * to_l).sum(dim=-1, keepdim=True).clamp(min=0.0)
        shaded = ((AMBIENT + DIFFUSE * cos) * col + SPECULAR).clamp(0, 1) * 255.0
        blended = (alpha * shaded + (1.0 - alpha) * bg.float()).clamp(0, 255).to(torch.uint8)
        return torch.where(rast[0, ..., 3:] > 0, blended, bg)


class _FfmpegWriter:
    def __init__(self, path: Path, width: int, height: int, fps: float):
        self.path = path
        self.tmp = path.with_suffix(".tmp.mp4")
        self.proc = subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                "-r", f"{fps:.6f}", "-i", "-",
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(self.tmp),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, rgb_u8: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(rgb_u8).tobytes())

    def close(self, commit: bool = True) -> None:
        if self.proc.stdin is not None and not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
        code = self.proc.wait()
        if not commit:
            self.tmp.unlink(missing_ok=True)
            return
        if code != 0:
            self.tmp.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg writer exited with code {code}")
        os.replace(self.tmp, self.path)


@torch.no_grad()
def render_videos(
    frame_dir: Path | str,
    verts_cam: np.ndarray,
    verts_world: np.ndarray,
    faces: torch.Tensor,
    K: np.ndarray,
    fps: float,
    output_dir: Path | str,
    stem: str,
    views: tuple[str, ...] = ("incam", "global", "incam_global"),
    device: str = "cuda",
) -> dict[str, Path]:
    """Render single-person incam mesh overlay, world view with floor shadow, and side-by-side MP4s."""
    return render_multi_person_videos(
        frame_dir=frame_dir,
        verts_cam_list=[verts_cam],
        verts_world_list=[verts_world],
        valid_masks=[np.ones(len(verts_cam), dtype=bool)],
        faces=faces,
        K=K,
        fps=fps,
        output_dir=output_dir,
        stem=stem,
        views=views,
        device=device,
    )


@torch.no_grad()
def render_multi_person_videos(
    frame_dir: Path | str,
    verts_cam_list: list[np.ndarray],
    verts_world_list: list[np.ndarray],
    valid_masks: list[np.ndarray],
    faces: torch.Tensor,
    K: np.ndarray,
    fps: float,
    output_dir: Path | str,
    stem: str,
    views: tuple[str, ...] = ("incam", "global", "incam_global"),
    device: str = "cuda",
) -> dict[str, Path]:
    """Render Z-buffered multi-color multi-person incam overlay, shared world view, and side-by-side MP4s."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = frame_paths(frame_dir)
    first = cv2.imread(str(paths[0]))
    H, W = (first.shape[0] // 2 * 2), (first.shape[1] // 2 * 2)
    N = len(verts_cam_list)
    T = len(verts_cam_list[0])
    vms = [np.asarray(m, dtype=bool) for m in valid_masks]
    colors = [MULTI_MESH_COLORS[i % len(MULTI_MESH_COLORS)] for i in range(N)]

    scale_side = min(1.0, 1920.0 / W) if "incam_global" in views and 2 * W > 3840 else 1.0
    out_paths = {v: out_dir / f"{stem}_{v}.mp4" for v in views}

    incam_r = _MeshRenderer(W, H, K, faces, device=device) if any(v in views for v in ("incam", "incam_global")) else None
    world_r = None
    if any(v in views for v in ("global", "incam_global")):
        if N == 1 and vms[0].all():
            Rw, Tw, g_len, g_cx, g_cz = _world_camera(verts_world_list[0])
        else:
            Rw, Tw, g_len, g_cx, g_cz = _world_camera_multi(verts_world_list, vms)
        f_w = float(np.hypot(W, H)) / float(np.hypot(36.0, 24.0)) * 26.0
        Kw = np.array([[f_w, 0, W / 2], [0, f_w, H / 2], [0, 0, 1]], dtype=np.float32)
        world_r = _MeshRenderer(W, H, Kw, faces, light=(0.0, 0.0, 0.0), device=device)
        Rw, Tw = Rw.to(device), Tw.to(device)
        ground = world_r.render_ground(Rw, Tw, g_len, g_cx, g_cz)

    writers = {}
    for v, p in out_paths.items():
        if v == "incam_global":
            sw, sh = int(round(2 * W * scale_side)) // 2 * 2, int(round(H * scale_side)) // 2 * 2
            writers[v] = _FfmpegWriter(p, sw, sh, fps)
        else:
            writers[v] = _FfmpegWriter(p, W, H, fps)

    desc = f"Rendering MHR videos ({N} {'person' if N == 1 else 'people'})"
    succeeded = False
    try:
        for i in tqdm(range(T), desc=desc, unit="frame"):
            active_ids = [p for p in range(N) if vms[p][i]]
            act_colors = [colors[p] for p in active_ids]
            imgs = {}
            if incam_r is not None:
                bgr = cv2.imread(str(paths[i]))[:H, :W]
                rgb = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).to(device)
                vc_list = [torch.from_numpy(verts_cam_list[p][i]).to(device) for p in active_ids]
                imgs["incam"] = incam_r.render_meshes_zbuf(vc_list, act_colors, rgb, alpha=0.84)
            if world_r is not None:
                vw_list = [torch.from_numpy(verts_world_list[p][i]).to(device) for p in active_ids]
                shad_list = []
                for vw in vw_list:
                    sh = vw.clone()
                    sh[:, 1] = 0.002
                    shad_list.append(sh @ Rw.mT + Tw)
                cov = world_r.coverage_multi(shad_list)
                bg_w = torch.where(cov, (ground.float() * SHADOW_BRIGHTNESS).to(torch.uint8), ground)
                vw_cam = [vw @ Rw.mT + Tw for vw in vw_list]
                imgs["global"] = world_r.render_meshes_zbuf(vw_cam, act_colors, bg_w, alpha=1.0)
            if "incam_global" in writers:
                side = torch.cat([imgs["incam"], imgs["global"]], dim=1).cpu().numpy()
                if scale_side < 0.999:
                    sw = int(round(2 * W * scale_side)) // 2 * 2
                    sh = int(round(H * scale_side)) // 2 * 2
                    side = cv2.resize(side, (sw, sh), interpolation=cv2.INTER_AREA)
                writers["incam_global"].write(side)
            if "incam" in writers:
                writers["incam"].write(imgs["incam"].cpu().numpy())
            if "global" in writers:
                writers["global"].write(imgs["global"].cpu().numpy())
        succeeded = True
    finally:
        for w in writers.values():
            w.close(commit=succeeded)
    return out_paths
