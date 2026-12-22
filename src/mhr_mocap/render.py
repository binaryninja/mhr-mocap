"""GPU nvdiffrast MHR mesh renderer (camera overlay, world view with floor shadow, side-by-side)."""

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
        rast = self._rast(verts, self.faces)
        fl = self.faces.long()
        tri = verts[fl]
        fn = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals = torch.zeros_like(verts).index_add_(0, fl.flatten(), fn.repeat_interleave(3, dim=0))
        attrs = torch.cat([verts, normals], dim=-1)[None].contiguous()
        pix, _ = self.dr.interpolate(attrs, rast, self.faces)
        pts, nrm = pix[0, ..., :3], F.normalize(pix[0, ..., 3:], dim=-1, eps=1e-6)
        to_l = F.normalize(self.light - pts, dim=-1, eps=1e-6)
        cos = (nrm * to_l).sum(dim=-1, keepdim=True).clamp(min=0.0)
        col = torch.tensor(color, dtype=torch.float32, device=verts.device)
        shaded = ((AMBIENT + DIFFUSE * cos) * col + SPECULAR * torch.ones_like(col)).clamp(0, 1) * 255.0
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

    def close(self) -> None:
        self.proc.stdin.close()
        code = self.proc.wait()
        if code != 0:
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
) -> dict[str, Path]:
    """Render incam mesh overlay, world view with floor shadow, and side-by-side MP4s."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = frame_paths(frame_dir)
    first = cv2.imread(str(paths[0]))
    H, W = (first.shape[0] // 2 * 2), (first.shape[1] // 2 * 2)
    T = len(verts_cam)

    # Cap side-by-side width to <= 3840 for H.264 compatibility
    scale_side = min(1.0, 1920.0 / W) if "incam_global" in views and 2 * W > 3840 else 1.0
    out_paths = {v: out_dir / f"{stem}_{v}.mp4" for v in views}

    incam_r = _MeshRenderer(W, H, K, faces) if any(v in views for v in ("incam", "incam_global")) else None
    world_r = None
    if any(v in views for v in ("global", "incam_global")):
        Rw, Tw, g_len, g_cx, g_cz = _world_camera(verts_world)
        f_w = float(np.hypot(W, H)) / float(np.hypot(36.0, 24.0)) * 26.0
        Kw = np.array([[f_w, 0, W / 2], [0, f_w, H / 2], [0, 0, 1]], dtype=np.float32)
        world_r = _MeshRenderer(W, H, Kw, faces, light=(0.0, 0.0, 0.0))
        Rw, Tw = Rw.cuda(), Tw.cuda()
        ground = world_r.render_ground(Rw, Tw, g_len, g_cx, g_cz)

    writers = {}
    for v, p in out_paths.items():
        if v == "incam_global":
            sw, sh = int(round(2 * W * scale_side)) // 2 * 2, int(round(H * scale_side)) // 2 * 2
            writers[v] = _FfmpegWriter(p, sw, sh, fps)
        else:
            writers[v] = _FfmpegWriter(p, W, H, fps)

    try:
        for i in tqdm(range(T), desc="Rendering MHR videos", unit="frame"):
            imgs = {}
            if incam_r is not None:
                bgr = cv2.imread(str(paths[i]))[:H, :W]
                rgb = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).cuda()
                vc = torch.from_numpy(verts_cam[i]).cuda()
                imgs["incam"] = incam_r.render_mesh(vc, rgb, alpha=0.84)
            if world_r is not None:
                vw = torch.from_numpy(verts_world[i]).cuda()
                shad = vw.clone()
                shad[:, 1] = 0.002
                cov = world_r.coverage(shad @ Rw.mT + Tw)
                bg_w = torch.where(cov, (ground.float() * SHADOW_BRIGHTNESS).to(torch.uint8), ground)
                imgs["global"] = world_r.render_mesh(vw @ Rw.mT + Tw, bg_w, alpha=1.0)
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
    finally:
        for w in writers.values():
            w.close()
    return out_paths
