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

from mhr_mocap.assets import resolve_sam3db_repo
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
        batch_size: int = 16,
        use_hand_decoder: bool = True,
        thresh_wrist_angle: float = 1.4,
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
            with torch.device(device):
                model, cfg = sam_3d_body.load_sam_3d_body(
                    str(ckpt_dir / "model.ckpt"),
                    device=device,
                    mhr_path=str(ckpt_dir / "assets" / "mhr_model.pt"),
                )

        self.model = model.eval()
        self.cfg = cfg
        self.device = device
        self.batch_size = batch_size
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
    ) -> dict[str, np.ndarray]:
        """Run batched SAM 3D Body across all frames.

        Args:
            frame_dir: directory of %06d.jpg frames
            boxes: (T, 4) person bounding boxes [x1, y1, x2, y2]
            K_fullimg: (T, 3, 3) camera intrinsics
            hand_boxes_2d: optional (T, 2, 4) [left, right] hand boxes from Sapiens2-1B
        Returns:
            dict of numpy arrays: global_rot (T,3), body_pose (T,130), hand (T,108),
            scale (T,28), shape (T,45), pred_cam_t (T,3), pred_keypoints_3d (T,70,3),
            pred_keypoints_2d (T,70,2), hand_valid (T,2)
        """
        paths = frame_paths(frame_dir)
        T = len(boxes)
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

        # Precompute MHR wrist indices
        hp = self.model.head_pose
        lowarm_idxs = torch.tensor([76, 40], device=self.device, dtype=torch.long)
        wrist_twist_idxs = torch.tensor([77, 41], device=self.device, dtype=torch.long)
        scale_r_mean = hp.scale_mean[8].item()
        scale_l_mean = hp.scale_mean[9].item()
        scale_r_std = hp.scale_comps[8, 8].item()
        scale_l_std = hp.scale_comps[9, 9].item()

        desc = f"SAM 3D Body ({'body+hands' if self.use_hand_decoder else 'body'})"
        with tqdm(total=T, desc=desc, unit="frame") as pbar:
            for s in range(0, T, self.batch_size):
                e = min(T, s + self.batch_size)
                B = e - s
                imgs = [cv2.cvtColor(cv2.imread(str(paths[i])), cv2.COLOR_BGR2RGB) for i in range(s, e)]
                H, W = imgs[0].shape[:2]
                K_b = torch.from_numpy(K_fullimg[s:e]).float()

                body_items = []
                for bi, idx in enumerate(range(s, e)):
                    it = self._prepare_batch(imgs[bi], self.tf_body, boxes[idx : idx + 1], cam_int=K_b[bi : bi + 1])
                    del it["img_ori"]
                    body_items.append(it)
                batch = self._collate_prepared(body_items, K_b)
                self.model._initialize_batch(batch)
                pose_out = self.model.forward_step(batch, decoder_type="body")
                mhr = pose_out["mhr"]
                hvalid = np.zeros((B, 2), dtype=bool)

                if self.use_hand_decoder:
                    # Prefer SAM's detected hand box; fall back to Sapiens2 hand box when SAM box is tiny
                    sam_lbox, sam_rbox = self.model._get_hand_box(pose_out, batch)
                    lbox = sam_lbox.copy()
                    rbox = sam_rbox.copy()
                    if hand_boxes_2d is not None:
                        for bi in range(B):
                            s2_l = hand_boxes_2d[s + bi, 0]
                            s2_r = hand_boxes_2d[s + bi, 1]
                            if (s2_l[2] - s2_l[0]) > 24 and (lbox[bi, 2] - lbox[bi, 0]) < 48:
                                lbox[bi] = s2_l
                            if (s2_r[2] - s2_r[0]) > 24 and (rbox[bi, 2] - rbox[bi, 0]) < 48:
                                rbox[bi] = s2_r

                    # Flip left hand horizontally for SAM's right-hand decoder
                    lbox_flip = lbox.copy()
                    lbox_flip[:, 0] = W - lbox[:, 2] - 1
                    lbox_flip[:, 2] = W - lbox[:, 0] - 1

                    l_items, r_items = [], []
                    for bi in range(B):
                        img_f = imgs[bi][:, ::-1].copy()
                        li = self._prepare_batch(img_f, self.tf_hand, lbox_flip[bi : bi + 1], cam_int=K_b[bi : bi + 1])
                        ri = self._prepare_batch(imgs[bi], self.tf_hand, rbox[bi : bi + 1], cam_int=K_b[bi : bi + 1])
                        del li["img_ori"], ri["img_ori"]
                        l_items.append(li)
                        r_items.append(ri)

                    batch_l = self._collate_prepared(l_items, K_b)
                    batch_r = self._collate_prepared(r_items, K_b)
                    lhand_out = self.model.forward_step(batch_l, decoder_type="hand")
                    rhand_out = self.model.forward_step(batch_r, decoder_type="hand")

                    # Unflip left hand output
                    lh = lhand_out["mhr_hand"]
                    rh = rhand_out["mhr_hand"]
                    lh["scale"][:, 9] = ((scale_r_mean + scale_r_std * lh["scale"][:, 8]) - scale_l_mean) / scale_l_std
                    lh["joint_global_rots"][:, 78] = lh["joint_global_rots"][:, 42].clone()
                    lh["joint_global_rots"][:, 78, [1, 2], :] *= -1
                    lh["hand"][:, :54] = lh["hand"][:, 54:]

                    # Wrist consistency & validity checks (matching SAM 3D Body's fusion rules)
                    ori_wrist_rm = self._roma.euler_to_rotmat(
                        "XZY", mhr["body_pose"][:, [41, 43, 42, 31, 33, 32]].unflatten(1, (2, 3))
                    )
                    lowarm_rots = mhr["joint_global_rots"][:, lowarm_idxs]
                    wrist_zero = lowarm_rots @ hp.joint_rotation[wrist_twist_idxs]
                    pred_wrist_global = torch.stack(
                        [lh["joint_global_rots"][:, 78], rh["joint_global_rots"][:, 42]], dim=1
                    )
                    fused_local = torch.einsum("kabc,kabd->kadc", pred_wrist_global, wrist_zero)
                    ang_diff = self._rot_angle_diff(ori_wrist_rm, fused_local)
                    valid_ang = ang_diff < self.thresh_wrist_angle
                    valid_sz = torch.stack(
                        [
                            (batch_l["bbox_scale"].flatten(0, 1) > 48).all(dim=1),
                            (batch_r["bbox_scale"].flatten(0, 1) > 48).all(dim=1),
                        ],
                        dim=1,
                    )
                    valid_in = torch.stack(
                        [
                            lh["pred_keypoints_2d_cropped"].abs().amax(dim=(1, 2)) < 0.55,
                            rh["pred_keypoints_2d_cropped"].abs().amax(dim=(1, 2)) < 0.55,
                        ],
                        dim=1,
                    )
                    valid = valid_ang & valid_sz & valid_in
                    hvalid = valid.cpu().numpy()

                    # Fuse valid hand finger poses & wrist twists cleanly into body MHR output
                    wrist_xzy = self._fix_wrist_euler(self._roma.rotmat_to_euler("XZY", fused_local))
                    cur_wrist = mhr["body_pose"][:, [41, 43, 42, 31, 33, 32]].unflatten(1, (2, 3))
                    mhr["body_pose"][:, [41, 43, 42, 31, 33, 32]] = torch.where(
                        valid.unsqueeze(-1), wrist_xzy, cur_wrist
                    ).flatten(1, 2)

                    upd_hand = torch.cat([lh["hand"][:, :54], rh["hand"][:, 54:]], dim=1).unflatten(1, (2, 54))
                    cur_hand = mhr["hand"].unflatten(1, (2, 54))
                    mhr["hand"] = torch.where(valid.unsqueeze(-1), upd_hand, cur_hand).flatten(1, 2)

                    # Re-evaluate MHR keypoints with fused hands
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
                pbar.update(B)

        out = {k: np.concatenate(v, axis=0) for k, v in accum.items()}
        out["hand_valid"] = np.concatenate(hand_valid_list, axis=0)
        return out
