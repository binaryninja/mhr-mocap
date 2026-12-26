"""Full-resolution Sapiens2-1B 70-keypoint detector with Flip-TTA and epistemic uncertainty.

Outputs ALL 70 MHR/Goliath keypoints (body + 6 foot + 42 hand + olecranon/cubital/acromion/neck)
at native 1024x768 resolution (or 576x432 in balanced mode), with horizontal flip test-time
augmentation and per-keypoint flip disagreement uncertainty.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tqdm import tqdm

from mhr_mocap.assets import gpu_vram_gb, resolve_sam3db_repo
from mhr_mocap.video import frame_paths

RESOLUTIONS = {"1024x768": 2, "576x432": 4, "448x336": 8}

MODEL_CFG = dict(
    type="PoseTopdownEstimator",
    backbone=dict(
        type="Sapiens2",
        arch="sapiens2_1b",
        img_size=(1024, 768),
        patch_size=16,
        final_norm=True,
        use_tokenizer=False,
        with_cls_token=True,
        out_type="featmap",
    ),
    decode_head=dict(
        type="PoseHeatmapHead",
        in_channels=1536,
        out_channels=308,
        deconv_out_channels=(1536, 1024),
        deconv_kernel_sizes=(4, 4),
        conv_out_channels=(768, 512, 256),
        conv_kernel_sizes=(1, 1, 1),
        loss_decode=dict(type="KeypointMSELoss", use_target_weight=True, loss_weight=10.0),
    ),
)
DATA_PREPROCESSOR_CFG = dict(
    type="ImagePreprocessor",
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
)


def mhr70_flip_indices(sam3db_repo: Path | None = None) -> np.ndarray:
    """Left/right symmetric channel permutation for the 70 MHR/Goliath keypoints."""
    repo = resolve_sam3db_repo(sam3db_repo)
    if repo is not None and str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from sam_3d_body.metadata.mhr70 import pose_info

    kp_info = pose_info["keypoint_info"]
    name_to_id = {v["name"]: k for k, v in kp_info.items()}
    return np.array([name_to_id[kp_info[i]["swap"]] if kp_info[i]["swap"] else i for i in range(70)], dtype=np.int64)


def _decode_udp_gpu(heatmaps: torch.Tensor, codec) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized GPU UDP (DARK) sub-pixel heatmap decoder."""
    B, C, H, W = heatmaps.shape
    flat = heatmaps.flatten(2)
    scores, peak = flat.max(dim=-1)
    kpts = torch.stack((peak % W, peak // W), dim=-1).to(torch.float32)
    kpts[scores <= 0] = -1

    ks = codec.blur_kernel_size
    sigma = 0.3 * ((ks - 1) * 0.5 - 1) + 0.8
    coords = torch.arange(ks, device=heatmaps.device, dtype=torch.float32)
    kernel = torch.exp(-((coords - (ks - 1) * 0.5) ** 2) / (2 * sigma * sigma))
    kernel /= kernel.sum()
    maps = heatmaps.reshape(B * C, 1, H, W)
    blurred = F.conv2d(maps, kernel.view(1, 1, 1, -1), padding=(0, ks // 2))
    blurred = F.conv2d(blurred, kernel.view(1, 1, -1, 1), padding=(ks // 2, 0))
    blurred = blurred.reshape(B, C, H, W)
    blurred *= heatmaps.amax(dim=(-2, -1), keepdim=True) / blurred.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    blurred = blurred.clamp_(1e-3, 50.0).log_()

    plane = (H + 2) * (W + 2)
    local = kpts[..., 0].to(torch.int64) + 1
    local += (kpts[..., 1].to(torch.int64) + 1) * (W + 2)
    local += torch.arange(C, device=heatmaps.device).view(1, -1) * plane

    def gather(offset: int):
        idx = torch.remainder(local + offset, C * plane)
        ch = idx // plane + torch.arange(B, device=heatmaps.device).view(-1, 1) * C
        sp = idx % plane
        y = (sp // (W + 2) - 1).clamp(0, H - 1)
        x = (sp % (W + 2) - 1).clamp(0, W - 1)
        return blurred.reshape(B * C, H, W)[ch, y, x]

    i0 = gather(0)
    ix1, iy1 = gather(1), gather(W + 2)
    ix1y1, ix1_y1_ = gather(W + 3), gather(-W - 3)
    ix1_, iy1_ = gather(-1), gather(-W - 2)
    dx, dy = 0.5 * (ix1 - ix1_), 0.5 * (iy1 - iy1_)
    deriv = torch.stack((dx, dy), dim=-1).unsqueeze(-1)
    dxx, dyy = ix1 - 2 * i0 + ix1_, iy1 - 2 * i0 + iy1_
    dxy = 0.5 * (ix1y1 - ix1 - iy1 + i0 + i0 - ix1_ - iy1_ + ix1_y1_)
    hess = torch.stack((dxx, dxy, dxy, dyy), dim=-1).reshape(B, C, 2, 2)
    eye = torch.eye(2, device=heatmaps.device, dtype=torch.float64)
    inv = torch.linalg.inv(hess.to(torch.float64) + np.finfo(np.float32).eps * eye)
    corr = (inv @ deriv.to(torch.float64)).squeeze(-1).to(torch.float32)
    # Clamp sub-pixel step to avoid wild steps on flat plateaus
    corr = corr.clamp(-1.5, 1.5)
    kpts.sub_(corr)
    return kpts.cpu().numpy(), scores.cpu().numpy()


class _CropDataset(torch.utils.data.Dataset):
    def __init__(self, paths: list[Path], boxes: np.ndarray, pipeline, preprocessor):
        self.paths, self.boxes, self.pipeline, self.preprocessor = paths, boxes, pipeline, preprocessor

    def __len__(self) -> int:
        return len(self.boxes)

    def __getitem__(self, idx: int) -> dict:
        img = cv2.imread(str(self.paths[idx]))
        if img is None:
            raise FileNotFoundError(f"Unreadable frame: {self.paths[idx]}")
        data = self.pipeline(dict(img=img, bbox=self.boxes[idx : idx + 1], bbox_score=np.ones(1, dtype=np.float32)))
        data = self.preprocessor(data)
        return dict(inputs=data["inputs"][0], meta=data["data_samples"]["meta"])


def _collate(batch):
    return dict(inputs=torch.stack([b["inputs"] for b in batch]), metas=[b["meta"] for b in batch])


class Sapiens2Detector70:
    """Sapiens2-1B 70-keypoint detector with batched Flip-TTA and disagreement uncertainty."""

    def __init__(
        self,
        checkpoint: Path | str,
        resolution: str = "1024x768",
        flip_tta: bool = True,
        device: str = "cuda",
        num_workers: int = 2,
        sam3db_repo: Path | None = None,
    ):
        import sapiens.pose.models  # noqa: F401
        from sapiens.engine.datasets import Compose
        from sapiens.pose.datasets import UDPHeatmap
        from sapiens.registry import MODELS

        if resolution not in RESOLUTIONS:
            raise ValueError(f"resolution must be one of {list(RESOLUTIONS)}")
        self.resolution = resolution
        self.flip_tta = flip_tta
        self.device = device
        self.num_workers = num_workers
        vram_gb = gpu_vram_gb(device)
        self._sequential_tta = bool(flip_tta and vram_gb is not None and vram_gb <= 12.0)
        if vram_gb is not None and vram_gb <= 12.0:
            self.batch_size = 1 if resolution == "1024x768" else min(2, RESOLUTIONS[resolution])
        else:
            self.batch_size = max(1, RESOLUTIONS[resolution] // (2 if flip_tta else 1))
        self.flip_idx = torch.from_numpy(mhr70_flip_indices(sam3db_repo)).long().to(device)

        h, w = map(int, resolution.split("x"))
        # Stream FP32 safetensors one tensor at a time directly to FP16 on target device (~2.85 GB VRAM
        # and ~50 MB CPU RAM peak instead of ~11.4 GB FP32 peak on GPU), enabling 6-11 GB Turing GPUs!
        with torch.device("meta"):
            model = MODELS.build(copy.deepcopy(MODEL_CFG))
        sd: dict[str, torch.Tensor] = {}
        with safe_open(str(checkpoint), framework="pt", device="cpu") as f:
            for k in f.keys():  # noqa: SIM118
                t = f.get_tensor(k)
                if t.is_floating_point():
                    t = t.half()
                sd[k] = t.to(device)
        missing, _ = model.load_state_dict(sd, strict=False, assign=True)
        del sd
        if missing or any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers()):
            # Fallback if a custom checkpoint omits initialized buffers
            model = MODELS.build(copy.deepcopy(MODEL_CFG))
            sd_cpu: dict[str, torch.Tensor] = {}
            with safe_open(str(checkpoint), framework="pt", device="cpu") as f:
                for k in f.keys():  # noqa: SIM118
                    t = f.get_tensor(k)
                    sd_cpu[k] = t.half() if t.is_floating_point() else t
            model.backbone.half()
            model.decode_head.half()
            model.load_state_dict(sd_cpu, strict=True, assign=True)
            del sd_cpu
            model.to(device)
        self.preprocessor = MODELS.build(copy.deepcopy(DATA_PREPROCESSOR_CFG)).cpu()
        model.eval()
        self.model = model

        self.pipeline = Compose(
            [
                dict(type="PoseGetBBoxCenterScale"),
                dict(type="PoseTopdownAffine", input_size=(w, h), use_udp=True),
                dict(type="PosePackInputs"),
            ]
        )
        self.codec = UDPHeatmap(input_size=(w, h), heatmap_size=(w // 4, h // 4), sigma=6)

    def _to_image_coords(self, kpts: np.ndarray, scores: np.ndarray, metas: list[dict]) -> np.ndarray:
        wh, hh = self.codec.heatmap_size
        scaled = kpts / np.array([wh - 1, hh - 1], dtype=np.float32) * np.array(self.codec.input_size, dtype=np.float32)
        out = np.empty((len(metas), 70, 3), dtype=np.float32)
        for i, meta in enumerate(metas):
            pts = (
                scaled[i] / np.asarray(meta["input_size"], dtype=np.float32)
                * np.asarray(meta["bbox_scale"], dtype=np.float32)
                + np.asarray(meta["bbox_center"], dtype=np.float32)
                - 0.5 * np.asarray(meta["bbox_scale"], dtype=np.float32)
            )
            out[i, :, :2] = pts
            out[i, :, 2] = scores[i]
        return out

    @torch.inference_mode()
    def __call__(
        self,
        frame_dir: Path | str,
        boxes: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Return {'kp2d': (T, 70, 3) [x, y, score], 'flip_err': (T, 70) pixel disagreement}.

        When `valid_mask` (T,) bool is provided, GPU inference runs ONLY on active frames;
        inactive frames have score=0.0 and flip_err=0.0.
        """
        paths = frame_paths(frame_dir)
        T = len(boxes)
        if valid_mask is None:
            active_idxs = np.arange(T, dtype=np.int64)
        else:
            active_idxs = np.flatnonzero(np.asarray(valid_mask, dtype=bool))

        kp2d = np.zeros((T, 70, 3), dtype=np.float32)
        flip_err = np.zeros((T, 70), dtype=np.float32)
        if len(active_idxs) == 0:
            return {"kp2d": kp2d, "flip_err": flip_err}

        active_paths = [paths[int(i)] for i in active_idxs]
        active_boxes = boxes[active_idxs].astype(np.float32)
        dataset = _CropDataset(active_paths, active_boxes, self.pipeline, self.preprocessor)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=_collate,
            **({"prefetch_factor": 2} if self.num_workers else {}),
        )
        kp2d_act = np.empty((len(active_idxs), 70, 3), dtype=np.float32)
        flip_err_act = np.zeros((len(active_idxs), 70), dtype=np.float32)
        cursor = 0
        desc = f"Sapiens2-1B ({self.resolution}{'+TTA' if self.flip_tta else ''})"
        with tqdm(total=len(active_idxs), desc=desc, unit="frame") as pbar:
            for batch in loader:
                inp = batch["inputs"].to(self.device).half()
                metas = batch["metas"]
                B = len(metas)
                if self.flip_tta:
                    if self._sequential_tta:
                        hm_o = self.model(inp)[:, :70].float()
                        hm_f = torch.flip(
                            self.model(torch.flip(inp, dims=[3]))[:, :70].float()[:, self.flip_idx],
                            dims=[3],
                        )
                    else:
                        inp_cat = torch.cat([inp, torch.flip(inp, dims=[3])], dim=0)
                        hm_all = self.model(inp_cat)[:, :70].float()
                        hm_o = hm_all[:B]
                        hm_f = torch.flip(hm_all[B:][:, self.flip_idx], dims=[3])
                    hm_avg = 0.5 * (hm_o + hm_f)
                    k_o, s_o = _decode_udp_gpu(hm_o, self.codec)
                    k_f, s_f = _decode_udp_gpu(hm_f, self.codec)
                    k_a, s_a = _decode_udp_gpu(hm_avg, self.codec)
                    pts_o = self._to_image_coords(k_o, s_o, metas)
                    pts_f = self._to_image_coords(k_f, s_f, metas)
                    pts_a = self._to_image_coords(k_a, s_a, metas)
                    # Use averaged heatmap location, conservative score
                    pts_a[..., 2] = np.minimum(pts_a[..., 2], 0.5 * (pts_o[..., 2] + pts_f[..., 2]))
                    kp2d_act[cursor : cursor + B] = pts_a
                    flip_err_act[cursor : cursor + B] = np.linalg.norm(pts_o[..., :2] - pts_f[..., :2], axis=-1)
                else:
                    hm = self.model(inp)[:, :70].float()
                    k, s = _decode_udp_gpu(hm, self.codec)
                    kp2d_act[cursor : cursor + B] = self._to_image_coords(k, s, metas)
                cursor += B
                pbar.update(B)
        kp2d[active_idxs] = kp2d_act
        flip_err[active_idxs] = flip_err_act
        return {"kp2d": kp2d, "flip_err": flip_err}


def hand_boxes_from_mhr70(
    kp2d: np.ndarray,
    threshold: float = 0.35,
    min_kpts: int = 5,
    flip_err: np.ndarray | None = None,
    max_flip_px: float = 28.0,
) -> np.ndarray:
    """Extract temporally smoothed (T, 2, 4) [left, right] hand boxes [x1, y1, x2, y2] from MHR-70."""
    # MHR70 left hand: 42..62 (wrist=62, fingers=42..61); right hand: 21..41 (wrist=41, fingers=21..40)
    T = len(kp2d)
    out = np.zeros((T, 2, 4), dtype=np.float32)
    for side, (sl, w_idx) in enumerate(((slice(42, 63), 62), (slice(21, 42), 41))):
        pts = kp2d[:, sl]
        ferr = flip_err[:, sl] if flip_err is not None else None
        raw_cs = np.zeros((T, 3), dtype=np.float32)  # cx, cy, size
        valid = np.zeros(T, dtype=bool)
        for t in range(T):
            m = pts[t, :, 2] > threshold
            if ferr is not None:
                m = m & (ferr[t] < max_flip_px)
            # Reject cross-body outliers far from a confident wrist
            w_ok = kp2d[t, w_idx, 2] > threshold and (flip_err is None or flip_err[t, w_idx] < max_flip_px)
            if w_ok and m.sum() >= min_kpts:
                wxy = kp2d[t, w_idx, :2]
                dists = np.linalg.norm(pts[t, :, :2] - wxy[None, :], axis=-1)
                med_d = float(np.median(dists[m]))
                m = m & (dists <= max(med_d * 3.0, 45.0))
            if m.sum() >= min_kpts:
                xy = pts[t, m, :2]
                x1, y1 = xy.min(axis=0)
                x2, y2 = xy.max(axis=0)
                s = max(float(x2 - x1), float(y2 - y1), 24.0) * 1.35
                raw_cs[t] = [0.5 * (x1 + x2), 0.5 * (y1 + y2), s]
                valid[t] = True

        # 3-frame median smoothing over valid frames to eliminate crop jitter
        if valid.sum() >= 3:
            sm_cs = raw_cs.copy()
            for t in range(T):
                if not valid[t]:
                    continue
                nb = [k for k in (t - 1, t, t + 1) if 0 <= k < T and valid[k]]
                if len(nb) >= 2:
                    sm_cs[t] = np.median(raw_cs[nb], axis=0)
            raw_cs = sm_cs

        for t in range(T):
            if valid[t]:
                cx, cy, s = raw_cs[t]
                out[t, side] = [cx - 0.5 * s, cy - 0.5 * s, cx + 0.5 * s, cy + 0.5 * s]
    return out
