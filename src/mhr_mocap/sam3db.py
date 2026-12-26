"""Batched SAM 3D Body (DINOv3) inference: full body + dedicated left/right hand decoders."""

from __future__ import annotations

import contextlib
import io
import logging
import re
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.transforms import ToTensor
from tqdm import tqdm

from mhr_mocap.assets import gpu_vram_gb, has_native_bf16, resolve_sam3db_repo
from mhr_mocap.video import frame_paths

_EXPECTED_MISSING = re.compile(
    r"backbone\.encoder\.mask_token|head_pose(_hand)?\.(hand_pose_comps_ori|mhr\..+)"
)


class _QuietFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if msg.startswith("Ignored kwargs: {'drop_path'"):
            return False
        if msg.startswith("The model and loaded state dict do not match exactly") and "unexpected key" not in msg:
            if "missing keys in source state_dict: " in msg:
                keys = msg.split("missing keys in source state_dict: ", 1)[1].strip().split(", ")
                if all(_EXPECTED_MISSING.fullmatch(k) for k in keys):
                    return False
        return True


@contextlib.contextmanager
def _quiet_load():
    flt = _QuietFilter()
    loggers = [logging.getLogger("sam_3d_body.utils.checkpoint"), logging.getLogger("dinov3")]
    for lg in loggers:
        lg.addFilter(flt)
    try:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Momentum is (not )?enabled")
            yield
    finally:
        for lg in loggers:
            lg.removeFilter(flt)


class BatchedSAM3DBody:
    """Runs SAM 3D Body (DINOv3) in GPU batches for full-body + dedicated high-res hands.

    Unlike ExMR (which only extracted a 1024-d token and discarded SAM 3D Body's 3D predictions),
    this keeps the complete MHR 3D pose, hand pose, shape, scale, camera translation, and 3D
    keypoints as high-accuracy initialization and 3D priors for spatio-temporal optimization.
    """

    def __init__(
        self,
        checkpoint_dir: Path | str,
        sam3db_repo: Path | None = None,
        device: str = "cuda",
        batch_size: int | None = None,
        use_hand_decoder: bool = True,
        thresh_wrist_angle: float = 1.85,
    ):
        repo = resolve_sam3db_repo(sam3db_repo)
        if repo is not None and str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        with _quiet_load():
            import roma
            import sam_3d_body
            from sam_3d_body.data.transforms import (
                Compose,
                GetBBoxCenterScale,
                TopdownAffine,
                VisionTransformWrapper,
            )
            from sam_3d_body.data.utils.prepare_batch import prepare_batch
            from sam_3d_body.models.modules.mhr_utils import (
                fix_wrist_euler,
                rotation_angle_difference,
            )
            from sam_3d_body.utils import recursive_to

            ckpt_dir = Path(checkpoint_dir)
            dev_obj = torch.device(str(device))
            use_turing_fp16 = dev_obj.type == "cuda" and torch.cuda.is_available() and not has_native_bf16(dev_obj)
            if use_turing_fp16:
                from sam_3d_body.models.meta_arch import SAM3DBody
                from sam_3d_body.utils.checkpoint import load_state_dict as sam_load_sd
                from sam_3d_body.utils.config import get_config

                cfg = get_config(str(ckpt_dir / "model_config.yaml"))
                cfg.defrost()
                cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = str(ckpt_dir / "assets" / "mhr_model.pt")
                if cfg.TRAIN.get("USE_FP16", False) and cfg.TRAIN.get("FP16_TYPE", "float16") == "bfloat16":
                    cfg.TRAIN.FP16_TYPE = "float16"
                cfg.freeze()
                model = SAM3DBody(cfg)
                ckpt_obj = torch.load(str(ckpt_dir / "model.ckpt"), map_location="cpu", weights_only=False)
                sam_load_sd(model, ckpt_obj.get("state_dict", ckpt_obj), strict=False)
                del ckpt_obj
            else:
                model, cfg = sam_3d_body.load_sam_3d_body(
                    str(ckpt_dir / "model.ckpt"),
                    device="cpu",
                    mhr_path=str(ckpt_dir / "assets" / "mhr_model.pt"),
                )
            # Deduplicate identical frozen MHR sub-module shared by body and hand heads (~662 MiB VRAM saved).
            if (
                hasattr(model, "head_pose")
                and hasattr(model, "head_pose_hand")
                and hasattr(model.head_pose, "mhr")
                and hasattr(model.head_pose_hand, "mhr")
            ):
                model.head_pose_hand.mhr = model.head_pose.mhr
            model = model.to(device)

        self.model = model.eval()
        self.cfg = cfg
        self.device = device
        if batch_size is None:
            vram_gb = gpu_vram_gb(device)
            if vram_gb is None or vram_gb >= 18.0:
                self.batch_size = 16
            elif vram_gb >= 9.5:
                self.batch_size = 4
            elif vram_gb >= 7.5:
                self.batch_size = 2
            else:
                self.batch_size = 1
        else:
            self.batch_size = int(batch_size)
        self.use_hand_decoder = use_hand_decoder
        self.thresh_wrist_angle = thresh_wrist_angle
        self._prepare_batch = prepare_batch
        self._roma = roma
        self._recursive_to = recursive_to
        self._fix_wrist_euler = fix_wrist_euler
        self._rot_angle_diff = rotation_angle_difference

        self.tf_body = Compose(
            [
                GetBBoxCenterScale(),
                TopdownAffine(input_size=cfg.MODEL.IMAGE_SIZE, use_udp=False),
                VisionTransformWrapper(ToTensor()),
            ]
        )
        self.tf_hand = Compose(
            [
                GetBBoxCenterScale(padding=0.9),
                TopdownAffine(input_size=cfg.MODEL.IMAGE_SIZE, use_udp=False),
                VisionTransformWrapper(ToTensor()),
            ]
        )

    def _collate_prepared(self, items: list[dict], K_batch: torch.Tensor) -> dict:
        batch = {}
        for k in items[0]:
            v0 = items[0][k]
            if isinstance(v0, torch.Tensor):
                batch[k] = torch.cat([it[k] for it in items], dim=0)
            else:
                batch[k] = [it[k] for it in items]
        batch["cam_int"] = K_batch
        return self._recursive_to(batch, self.device)

    @torch.no_grad()
    def __call__(
        self,
        frame_dir: Path | str,
        boxes: np.ndarray,
        K_fullimg: np.ndarray,
        hand_boxes_2d: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Run batched SAM 3D Body across active frames (skipping absent frames if `valid_mask` is sparse).

        Args:
            frame_dir: directory of %06d.jpg frames
            boxes: (T, 4) person bounding boxes [x1, y1, x2, y2]
            K_fullimg: (T, 3, 3) camera intrinsics
            hand_boxes_2d: optional (T, 2, 4) [left, right] hand boxes from Sapiens2-1B
            valid_mask: optional (T,) bool mask of active frames
        Returns:
            dict of numpy arrays: global_rot (T,3), body_pose (T,130), hand (T,108),
            scale (T,28), shape (T,45), pred_cam_t (T,3), pred_keypoints_3d (T,70,3),
            pred_keypoints_2d (T,70,2), hand_valid (T,2), wrist_valid (T,2)
        """
        paths = frame_paths(frame_dir)
        T = len(boxes)
        if valid_mask is None:
            active_idxs = np.arange(T, dtype=np.int64)
            v_mask = np.ones(T, dtype=bool)
        else:
            v_mask = np.asarray(valid_mask, dtype=bool)
            active_idxs = np.flatnonzero(v_mask)
        N_act = len(active_idxs)
        keys = (
            "global_rot",
            "body_pose",
            "hand",
            "scale",
            "shape",
            "pred_cam_t",
            "pred_keypoints_3d",
            "pred_keypoints_2d",
        )
        accum: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        hand_valid_list: list[np.ndarray] = []
        wrist_valid_list: list[np.ndarray] = []

        # Precompute MHR wrist indices
        hp = self.model.head_pose
        lowarm_idxs = torch.tensor([76, 40], device=self.device, dtype=torch.long)
        wrist_twist_idxs = torch.tensor([77, 41], device=self.device, dtype=torch.long)
        scale_r_mean = hp.scale_mean[8].item()
        scale_l_mean = hp.scale_mean[9].item()
        scale_r_std = hp.scale_comps[8, 8].item()
        scale_l_std = hp.scale_comps[9, 9].item()

        desc = f"SAM 3D Body ({'body+hands' if self.use_hand_decoder else 'body'})"
        with tqdm(total=N_act, desc=desc, unit="frame") as pbar:
            for s in range(0, N_act, self.batch_size):
                e = min(N_act, s + self.batch_size)
                batch_fidxs = active_idxs[s:e]
                B = len(batch_fidxs)
                imgs = [cv2.cvtColor(cv2.imread(str(paths[int(fi)])), cv2.COLOR_BGR2RGB) for fi in batch_fidxs]
                H, W = imgs[0].shape[:2]
                K_b = torch.from_numpy(K_fullimg[batch_fidxs]).float()

                body_items = []
                for bi, fi in enumerate(batch_fidxs):
                    idx = int(fi)
                    it = self._prepare_batch(imgs[bi], self.tf_body, boxes[idx : idx + 1], cam_int=K_b[bi : bi + 1])
                    del it["img_ori"]
                    body_items.append(it)
                batch = self._collate_prepared(body_items, K_b)
                self.model._initialize_batch(batch)
                pose_out = self.model.forward_step(batch, decoder_type="body")
                mhr = pose_out["mhr"]
                hvalid = np.zeros((B, 2), dtype=bool)
                wvalid = np.zeros((B, 2), dtype=bool)

                if self.use_hand_decoder:
                    # Fuse SAM's hand box with Sapiens2's Flip-TTA-filtered hand box:
                    # prevents SAM's hand crop from jumping onto the opposite hand when hands cross
                    # and recovers small/distant hands cleanly.
                    sam_lbox, sam_rbox = self.model._get_hand_box(pose_out, batch)
                    lbox = sam_lbox.copy()
                    rbox = sam_rbox.copy()
                    if hand_boxes_2d is not None:
                        for bi, fi in enumerate(batch_fidxs):
                            f_i = int(fi)
                            for box_arr, s2_b in ((lbox, hand_boxes_2d[f_i, 0]), (rbox, hand_boxes_2d[f_i, 1])):
                                s2_w = float(s2_b[2] - s2_b[0])
                                if s2_w <= 20.0:
                                    continue
                                sam_w = float(box_arr[bi, 2] - box_arr[bi, 0])
                                s2_c = 0.5 * (s2_b[:2] + s2_b[2:])
                                sam_c = 0.5 * (box_arr[bi, :2] + box_arr[bi, 2:])
                                center_dist = float(np.linalg.norm(s2_c - sam_c))
                                if sam_w < 64.0 or center_dist > 0.55 * max(s2_w, sam_w):
                                    # Sapiens2 box is reliable and SAM box is tiny or jumped across hands
                                    box_arr[bi] = s2_b
                                else:
                                    # Smoothly blend box center & conservative envelope size
                                    bc = 0.55 * s2_c + 0.45 * sam_c
                                    bs = max(0.55 * s2_w + 0.45 * sam_w, 0.9 * s2_w)
                                    box_arr[bi] = [bc[0] - 0.5 * bs, bc[1] - 0.5 * bs, bc[0] + 0.5 * bs, bc[1] + 0.5 * bs]

                    # Flip left hand horizontally for SAM's right-hand decoder
                    lbox_flip = lbox.copy()
                    lbox_flip[:, 0] = W - lbox[:, 2] - 1
                    lbox_flip[:, 2] = W - lbox[:, 0] - 1

                    # Run left and right hand decoders sequentially to keep peak VRAM low on 6-11 GB GPUs
                    l_items = []
                    for bi in range(B):
                        img_f = imgs[bi][:, ::-1].copy()
                        li = self._prepare_batch(img_f, self.tf_hand, lbox_flip[bi : bi + 1], cam_int=K_b[bi : bi + 1])
                        del li["img_ori"]
                        l_items.append(li)
                    batch_l = self._collate_prepared(l_items, K_b)
                    sc_l = batch_l["bbox_scale"].flatten(0, 1).clone()
                    lhand_out = self.model.forward_step(batch_l, decoder_type="hand")
                    lh_raw = lhand_out["mhr_hand"]
                    lh_scale_9 = ((scale_r_mean + scale_r_std * lh_raw["scale"][:, 8]) - scale_l_mean) / scale_l_std
                    lh_rot_78 = lh_raw["joint_global_rots"][:, 42].clone()
                    lh_rot_78[:, [1, 2], :] *= -1
                    lh_hand_54 = lh_raw["hand"][:, 54:].clone()
                    lh_kp2d_crop = lh_raw["pred_keypoints_2d_cropped"][:, 21:42].clone()
                    lh_w2d = lh_raw["pred_keypoints_2d"][:, 41].clone()
                    lh_w2d[:, 0] = W - 1 - lh_w2d[:, 0]
                    del batch_l, lhand_out, lh_raw, l_items

                    r_items = []
                    for bi in range(B):
                        ri = self._prepare_batch(imgs[bi], self.tf_hand, rbox[bi : bi + 1], cam_int=K_b[bi : bi + 1])
                        del ri["img_ori"]
                        r_items.append(ri)
                    batch_r = self._collate_prepared(r_items, K_b)
                    sc_r = batch_r["bbox_scale"].flatten(0, 1).clone()
                    rhand_out = self.model.forward_step(batch_r, decoder_type="hand")
                    rh_raw = rhand_out["mhr_hand"]
                    rh_scale_8 = rh_raw["scale"][:, 8].clone()
                    rh_rot_42 = rh_raw["joint_global_rots"][:, 42].clone()
                    rh_hand_54 = rh_raw["hand"][:, 54:].clone()
                    rh_kp2d_crop = rh_raw["pred_keypoints_2d_cropped"][:, 21:42].clone()
                    rh_w2d = rh_raw["pred_keypoints_2d"][:, 41].clone()
                    del batch_r, rhand_out, rh_raw, r_items

                    # Decoupled validity checks:
                    # 1. Crop size (>28px recovers distant hands while rejecting degenerate boxes)
                    valid_sz = torch.stack([(sc_l > 28.0).all(dim=1), (sc_r > 28.0).all(dim=1)], dim=1)
                    # 2. Check ONLY the 21 hand keypoints (indices 21..41 in right/flipped-left hand crop),
                    #    NOT all 70 body keypoints!
                    valid_in = torch.stack(
                        [
                            lh_kp2d_crop.abs().amax(dim=(1, 2)) < 0.62,
                            rh_kp2d_crop.abs().amax(dim=(1, 2)) < 0.62,
                        ],
                        dim=1,
                    )
                    # Finger validity depends ONLY on crop size & in-crop visibility (NOT body forearm twist!)
                    valid_fingers = valid_sz & valid_in

                    # 3. Wrist orientation consistency + 2D wrist proximity (guards against swapped hands)
                    ori_wrist_rm = self._roma.euler_to_rotmat(
                        "XZY", mhr["body_pose"][:, [41, 43, 42, 31, 33, 32]].unflatten(1, (2, 3))
                    )
                    lowarm_rots = mhr["joint_global_rots"][:, lowarm_idxs]
                    wrist_zero = lowarm_rots @ hp.joint_rotation[wrist_twist_idxs]
                    pred_wrist_global = torch.stack([lh_rot_78, rh_rot_42], dim=1)
                    fused_local = torch.einsum("kabc,kabd->kadc", pred_wrist_global, wrist_zero)
                    ang_diff = self._rot_angle_diff(ori_wrist_rm, fused_local)
                    valid_ang = ang_diff < self.thresh_wrist_angle

                    body_lw2d = mhr["pred_keypoints_2d"][:, 62]
                    body_rw2d = mhr["pred_keypoints_2d"][:, 41]
                    wdist_l = (lh_w2d - body_lw2d).norm(dim=-1) / sc_l[:, 0].clamp(min=28.0)
                    wdist_r = (rh_w2d - body_rw2d).norm(dim=-1) / sc_r[:, 0].clamp(min=28.0)
                    valid_wpos = torch.stack([wdist_l < 0.55, wdist_r < 0.55], dim=1)

                    valid_wrist = valid_fingers & valid_ang & valid_wpos
                    hvalid = valid_fingers.cpu().numpy()
                    wvalid = valid_wrist.cpu().numpy()

                    # Fuse valid wrist twists cleanly into body MHR output
                    wrist_xzy = self._fix_wrist_euler(self._roma.rotmat_to_euler("XZY", fused_local))
                    cur_wrist = mhr["body_pose"][:, [41, 43, 42, 31, 33, 32]].unflatten(1, (2, 3))
                    mhr["body_pose"][:, [41, 43, 42, 31, 33, 32]] = torch.where(
                        valid_wrist.unsqueeze(-1), wrist_xzy, cur_wrist
                    ).flatten(1, 2)

                    # Fuse ALL valid high-res finger poses AND hand scales (scale[:, 9]=left, scale[:, 8]=right)!
                    upd_hand = torch.cat([lh_hand_54, rh_hand_54], dim=1).unflatten(1, (2, 54))
                    cur_hand = mhr["hand"].unflatten(1, (2, 54))
                    mhr["hand"] = torch.where(valid_fingers.unsqueeze(-1), upd_hand, cur_hand).flatten(1, 2)
                    mhr["scale"][:, 9] = torch.where(valid_fingers[:, 0], lh_scale_9, mhr["scale"][:, 9])
                    mhr["scale"][:, 8] = torch.where(valid_fingers[:, 1], rh_scale_8, mhr["scale"][:, 8])

                    # Re-evaluate MHR keypoints with fused hands, wrists, and hand scales
                    _, j3d, _, _, _ = hp.mhr_forward(
                        global_trans=torch.zeros_like(mhr["global_rot"]),
                        global_rot=mhr["global_rot"],
                        body_pose_params=mhr["body_pose"],
                        hand_pose_params=mhr["hand"],
                        scale_params=mhr["scale"],
                        shape_params=mhr["shape"],
                        expr_params=mhr["face"],
                        return_keypoints=True,
                        return_joint_coords=True,
                        return_model_params=True,
                        return_joint_rotations=True,
                    )
                    j3d = j3d[:, :70]
                    j3d[..., [1, 2]] *= -1
                    mhr["pred_keypoints_3d"] = j3d
                    proj = j3d + mhr["pred_cam_t"][:, None, :]
                    fx = K_b[:, 0, 0].to(self.device)[:, None, None]
                    fy = K_b[:, 1, 1].to(self.device)[:, None, None]
                    cxy = K_b[:, [0, 1], [2, 2]].to(self.device)[:, None, :]
                    uv = torch.cat([proj[..., 0:1] * fx, proj[..., 1:2] * fy], dim=-1) / proj[..., 2:3].clamp(min=0.1) + cxy
                    mhr["pred_keypoints_2d"] = uv

                for k in keys:
                    accum[k].append(mhr[k].detach().cpu().numpy().astype(np.float32))
                hand_valid_list.append(hvalid)
                wrist_valid_list.append(wvalid)
                pbar.update(B)

        if N_act == T:
            out = {k: np.concatenate(v, axis=0) for k, v in accum.items()}
            out["hand_valid"] = np.concatenate(hand_valid_list, axis=0)
            out["wrist_valid"] = np.concatenate(wrist_valid_list, axis=0)
            return out

        # Scatter active-frame predictions into full (T, ...) arrays and linearly bridge inactive frames
        out: dict[str, np.ndarray] = {}
        t_all = np.arange(T, dtype=np.float64)
        t_ok = active_idxs.astype(np.float64)
        for k in keys:
            act_arr = np.concatenate(accum[k], axis=0)
            full = np.zeros((T,) + act_arr.shape[1:], dtype=np.float32)
            full[active_idxs] = act_arr
            if N_act > 0 and N_act < T:
                flat = full.reshape(T, -1)
                act_flat = act_arr.reshape(N_act, -1)
                for c in range(flat.shape[1]):
                    flat[:, c] = np.interp(t_all, t_ok, act_flat[:, c])
                full = flat.reshape(full.shape)
            out[k] = full
        hv = np.zeros((T, 2), dtype=bool)
        wv = np.zeros((T, 2), dtype=bool)
        if N_act > 0:
            hv[active_idxs] = np.concatenate(hand_valid_list, axis=0)
            wv[active_idxs] = np.concatenate(wrist_valid_list, axis=0)
        out["hand_valid"] = hv
        out["wrist_valid"] = wv
        return out
