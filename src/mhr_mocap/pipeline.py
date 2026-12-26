"""End-to-end cached pipeline: video -> perception -> differentiable MHR optimization -> ExMR-compatible outputs.

Supports both:
- Single-person mode (default, `max_people=1, multi_person=False`): 100% drop-in ExMR output layout.
- Multi-person mode (`multi_person=True` or `max_people=0` or `max_people>=2`):
  * Permissive BSD-3-Clause Faster R-CNN v2 + pure-Python multi-person Kalman ByteTrack
  * Multi-person masked scene calibration (MoGe-2), visual verticals, and pycolmap VO
  * Shared floor plane calibrated jointly across all standing people
  * Cross-person 2D foreground-occlusion attenuation & joint inter-person 3D collision avoidance
  * ONE shared Y-up world coordinate frame across every person's BVH, AMASS, results.npz & renders
"""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from mhr_mocap.assets import Assets
from mhr_mocap.camera import (
    anchor_rotations_to_scene_gravity,
    detect_background_pixel_shake,
    estimate_camera_rotations_masked,
    estimate_K,
    estimate_visual_roll_from_verticals,
)
from mhr_mocap.export import resample_motion, save_amass, save_bvh, save_results
from mhr_mocap.ground import compute_shoe_optical_flow
from mhr_mocap.keypoints import Sapiens2Detector70, hand_boxes_from_mhr70
from mhr_mocap.mapping import (
    JOINT_NAMES_76,
    extract_76_joints,
    extract_canonical_smplx_params,
    project_joints_2d,
)
from mhr_mocap.mhr_model import MHRBodyModel
from mhr_mocap.optimizer import OptimizerConfig, optimize_multi_person_scene, optimize_sequence
from mhr_mocap.sam3db import BatchedSAM3DBody
from mhr_mocap.scene_calib import estimate_scene_calibration
from mhr_mocap.tracker import LEGACY_YOLO_DETECTORS, PersonTrack, PersonTracker
from mhr_mocap.video import cut_or_resample, extract_frames, probe_video
from mhr_mocap.world import compute_shared_world_transform, compute_world_transform

log = logging.getLogger("mhr_mocap")


@dataclass
class Options:
    mode: str = "accurate"  # "fast", "balanced", "accurate"
    detector: str | None = None  # override: "fasterrcnn_v2", "fasterrcnn_v2_fast", "fcos", "rtdetrv2_r50", "rtdetrv2_r101", or optional legacy "yolo11m"/"yolo11x"
    sapiens2_resolution: str | None = None  # override: "448x336", "576x432", "1024x768"
    flip_tta: bool | None = None  # override Sapiens2 Flip-TTA
    use_hand_decoder: bool | None = None  # override SAM 3D Body dedicated hand decoder
    static_cam: bool = False  # True for tripod / wall-locked cameras (zero-drift world frame)
    snap_to_ground: bool = False  # optional gentle vertical snap on static/long clips
    start: float | None = None
    end: float | None = None
    f_mm: float | None = None  # known 35mm-equivalent focal length (else auto-estimated via MoGe-2 or ~43mm)
    auto_fov: bool = True  # automatically estimate focal length via MoGe-2 when f_mm is None
    scene_calib: bool = True  # estimate person-masked floor normal via MoGe-2 for world-gravity calibration
    fps30: bool = False
    export_fps: float | None = None
    smoothing: str = "global"  # kept for ExMR CLI compatibility (handled directly by optimizer)
    render: bool = True
    keep_frames: bool = False
    device: str = "cuda"
    # Multi-person controls (default: single-person mode for 100% ExMR backwards compatibility)
    multi_person: bool = False  # True enables multi-person tracking & scene layout (all detected people unless max_people>=2)
    max_people: int = 1  # 1 = single-person default; 0 = all detected people; N >= 2 = top N by prominence
    min_track_frames: int = 10  # minimum valid frames for secondary tracks
    min_box_height_frac: float = 0.12  # minimum median box height / image height to filter tiny bystanders
    interperson_collision: bool = True  # joint 3D collision avoidance between co-visible people
    # Optional precomputed boxes: (T, 4) for single-person, or (N, T, 4) / list[PersonTrack] for multi-person
    boxes_override: np.ndarray | list[PersonTrack] | None = None

    @property
    def is_multi_person(self) -> bool:
        return bool(self.multi_person or self.max_people != 1)

    @property
    def effective_max_people(self) -> int:
        if self.multi_person and self.max_people == 1:
            return 0  # `--multi-person` without `--max-people` means all detected people
        return int(self.max_people)

    def resolved(self) -> dict:
        presets = {
            "fast": dict(detector="fasterrcnn_v2_fast", sapiens2_resolution="576x432", flip_tta=False, use_hand_decoder=False, iters1=70, iters2=80, iters3=45),
            "balanced": dict(detector="fasterrcnn_v2", sapiens2_resolution="1024x768", flip_tta=False, use_hand_decoder=True, iters1=95, iters2=110, iters3=65),
            "accurate": dict(detector="fasterrcnn_v2", sapiens2_resolution="1024x768", flip_tta=True, use_hand_decoder=True, iters1=110, iters2=130, iters3=80),
        }
        if self.mode not in presets:
            raise ValueError(f"mode must be one of {list(presets)}")
        p = dict(presets[self.mode])
        if self.detector is not None:
            p["detector"] = self.detector
        if self.sapiens2_resolution is not None:
            p["sapiens2_resolution"] = self.sapiens2_resolution
        if self.flip_tta is not None:
            p["flip_tta"] = self.flip_tta
        if self.use_hand_decoder is not None:
            p["use_hand_decoder"] = self.use_hand_decoder
        p["multi_person"] = self.is_multi_person
        p["max_people"] = self.effective_max_people
        return p


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _cache_load(path: Path, settings: dict):
    if not path.is_file():
        return None
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if obj.get("settings") == settings:
        return obj["value"]
    return None


def _cache_save(path: Path, settings: dict, value) -> None:
    tmp = path.with_suffix(".tmp.pt")
    torch.save({"settings": settings, "value": value}, tmp)
    os.replace(tmp, path)


def _tracks_from_override(override: np.ndarray | list[PersonTrack], T: int) -> list[PersonTrack]:
    if isinstance(override, list) and override and isinstance(override[0], PersonTrack):
        return override
    arr = np.asarray(override, dtype=np.float32)
    if arr.ndim == 2:
        assert arr.shape == (T, 4), f"boxes_override shape {arr.shape} != ({T}, 4)"
        return [
            PersonTrack(
                track_id=0,
                boxes=arr,
                valid=np.ones(T, dtype=bool),
                observed=np.ones(T, dtype=bool),
                scores=np.ones(T, dtype=np.float32),
                prominence=1.0,
            )
        ]
    if arr.ndim == 3:
        assert arr.shape[1:] == (T, 4), f"boxes_override shape {arr.shape} != (N, {T}, 4)"
        out: list[PersonTrack] = []
        for i in range(len(arr)):
            valid = np.isfinite(arr[i]).all(axis=-1) & ((arr[i, :, 2] - arr[i, :, 0]) > 1.0)
            b = arr[i].copy()
            if valid.any() and not valid.all():
                good = np.flatnonzero(valid)
                for fi in np.flatnonzero(~valid):
                    b[fi] = b[good[int(np.argmin(np.abs(good - fi)))]]
            out.append(
                PersonTrack(
                    track_id=i,
                    boxes=b,
                    valid=valid,
                    observed=valid.copy(),
                    scores=valid.astype(np.float32),
                    prominence=float(valid.sum()),
                )
            )
        return out
    raise ValueError(f"Unsupported boxes_override shape: {arr.shape}")


def _build_person_results(
    mhr: MHRBodyModel,
    opt_params: dict[str, np.ndarray],
    floor_cal,
    contacts,
    wxf,
    track: PersonTrack,
    kp2d_70: np.ndarray,
    flip_err: np.ndarray,
    K_fullimg: np.ndarray,
    fps: float,
) -> tuple[dict, np.ndarray, np.ndarray, float]:
    """Assemble ExMR-compatible per-person results dict, world verts, rest_joints_76, and 2D reproj error."""
    jc_gl_src = opt_params["jcoords_cam_smooth"]
    kp_gl_src = opt_params["kps70_cam_smooth"]
    jr_gl_src = opt_params["jrots_native_smooth"]
    v_gl_src = opt_params["verts_cam_smooth"]

    jcoords_world = np.einsum("tij,tkj->tki", wxf.R_c2w, jc_gl_src) + wxf.t_c2w[:, None, :]
    kps70_world = np.einsum("tij,tkj->tki", wxf.R_c2w, kp_gl_src) + wxf.t_c2w[:, None, :]
    verts_world = np.einsum("tij,tvj->tvi", wxf.R_c2w, v_gl_src) + wxf.t_c2w[:, None, :]

    joints_incam = extract_76_joints(opt_params["jcoords_cam"], opt_params["kps70_cam"], mhr.joint_names)
    joints_global = extract_76_joints(jcoords_world, kps70_world, mhr.joint_names)
    joints_2d = project_joints_2d(joints_incam, K_fullimg)

    rest = mhr.rest_pose(torch.from_numpy(opt_params["scale"]), torch.from_numpy(opt_params["shape"]))
    rest_jcoords = rest["jcoords"][0].cpu().numpy()
    rest_kps70 = rest["kps70"][0].cpu().numpy()
    rest_jrots = rest["jrots_native"][0].cpu().numpy()
    rest_joints_76 = extract_76_joints(
        rest_jcoords[None], rest_kps70[None], mhr.joint_names, use_skel_pivots=True
    )[0]

    smplx_incam, _ = extract_canonical_smplx_params(
        jrots_native=opt_params["jrots_native"],
        rest_jrots_native=rest_jrots,
        jcoords_cam=opt_params["jcoords_cam"],
        jcoords_world=jcoords_world,
        rest_jcoords_native=rest_jcoords,
        R_c2w=wxf.R_c2w,
        mhr_joint_names=mhr.joint_names,
        shape_mhr=opt_params["shape"],
    )
    _, smplx_global = extract_canonical_smplx_params(
        jrots_native=jr_gl_src,
        rest_jrots_native=rest_jrots,
        jcoords_cam=jc_gl_src,
        jcoords_world=jcoords_world,
        rest_jcoords_native=rest_jcoords,
        R_c2w=wxf.R_c2w,
        mhr_joint_names=mhr.joint_names,
        shape_mhr=opt_params["shape"],
    )

    reproj_70 = project_joints_2d(opt_params["kps70_cam"], K_fullimg)
    conf_mask = (kp2d_70[:, :21, 2] > 0.35) & track.valid[:, None]
    reproj_err_px = (
        float(np.linalg.norm(reproj_70[:, :21][conf_mask] - kp2d_70[:, :21, :2][conf_mask], axis=-1).mean())
        if conf_mask.any()
        else 0.0
    )

    results = {
        # Exact ExMR-compatible keys
        "smplx_incam": smplx_incam,
        "smplx_global": smplx_global,
        "static_conf_logits": contacts.static_conf_logits,
        "foot_contact": contacts.foot_contact,
        "K_fullimg": K_fullimg,
        "bbx_xyxy": track.boxes,
        "fps": float(fps),
        "joints_incam": joints_incam,
        "joints_global": joints_global,
        "joints_2d": joints_2d,
        "joint_names": list(JOINT_NAMES_76),
        # Rich native MHR + physical grounding + track metadata
        "track_id": np.int32(track.track_id),
        "valid_mask": track.valid,
        "observed_mask": track.observed,
        "det_scores": track.scores,
        "foot_state": contacts.foot_state,
        "foot_part_contact": contacts.part_contact,
        "is_flight": contacts.is_flight,
        "floor_up_cam": floor_cal.up_cam,
        "floor_d_cam": np.float32(floor_cal.floor_d),
        "R_c2w": wxf.R_c2w,
        "t_c2w": wxf.t_c2w,
        "mhr_global_rot": opt_params["global_rot"],
        "mhr_body_pose": opt_params["body_pose"],
        "mhr_hand_pose": opt_params["hand"],
        "mhr_scale": opt_params["scale"],
        "mhr_shape": opt_params["shape"],
        "mhr_cam_t": opt_params["cam_t"],
        "kp2d_sapiens70": kp2d_70,
        "kp2d_flip_err": flip_err,
    }
    return results, verts_world, rest_joints_76, reproj_err_px


def run_video(
    video_path: Path | str,
    output_dir: Path | str,
    options: Options | None = None,
    assets: Assets | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict:
    """Reconstruct accurate 3D human body, foot, and hand motion from a monocular video.

    Single-person mode (default): writes ExMR-compatible outputs directly to `output_dir`:
      - results.npz, results.pt, <name>.bvh, <name>_amass.npz
      - <name>_incam.mp4, <name>_global.mp4, <name>_incam_global.mp4 (when render=True)
      - run.json

    Multi-person mode (`multi_person=True` or `max_people != 1`):
      - Shared root outputs: scene.json, results_multi.npz, run.json, and combined Z-buffered
        multi-color <name>_incam.mp4, <name>_global.mp4, <name>_incam_global.mp4
      - Per-person subfolders `person_00/`, `person_01/`, ... each with ExMR-compatible
        results.npz, results.pt, <name>_pXX.bvh, <name>_pXX_amass.npz in ONE shared world frame.
    """
    t_start = time.perf_counter()
    options = options or Options()
    assets = assets or Assets()
    cfg = options.resolved()
    assets.check(detector=cfg["detector"], pose_backend="sapiens2")

    video_path = Path(video_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = output_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem
    work_video = video_path
    cut_path = None
    if options.start is not None or options.end is not None:
        meta = probe_video(video_path)
        resample_fps = 30.0 if (options.fps30 and abs(meta["fps"] - 30.0) >= 0.5) else None
        cut_path = output_dir / f"{stem}_segment.mp4"
        work_video = cut_or_resample(video_path, cut_path, options.start, options.end, fps=resample_fps)
    elif options.fps30:
        meta = probe_video(video_path)
        if abs(meta["fps"] - 30.0) >= 0.5:
            cut_path = output_dir / f"{stem}_30fps.mp4"
            work_video = cut_or_resample(video_path, cut_path, fps=30.0)

    def _report(stage: str, pct: float) -> None:
        if progress_cb is not None:
            try:
                progress_cb(stage, float(pct))
            except Exception:
                pass

    _report("extract_frames", 0.05)
    frame_dir = output_dir / "frames"
    T, W, H, fps = extract_frames(work_video, frame_dir)
    multi_mode = options.is_multi_person
    eff_max_people = options.effective_max_people
    log.info(
        "Video %s: %d frames, %dx%d @ %.2f fps (%s)",
        video_path.name,
        T,
        W,
        H,
        fps,
        "multi-person" if multi_mode else "single-person",
    )

    base_sig = {"video": str(work_video), "T": T, "W": W, "H": H}

    # 1. Person detection & tracking (permissive torchvision Faster R-CNN v2 + pure-Python ByteTrack)
    _report("tracking", 0.12)
    if options.boxes_override is not None:
        tracks = _tracks_from_override(options.boxes_override, T)
        if len(tracks) > 1:
            multi_mode = True
    else:
        tr_sig = {
            **base_sig,
            "detector": cfg["detector"],
            "max_people": eff_max_people,
            "min_track_frames": options.min_track_frames,
            "min_box_height_frac": round(float(options.min_box_height_frac), 3),
            "tracker_v": 3,
        }
        cached_tr = _cache_load(cache / "tracks.pt", tr_sig)
        if cached_tr is None:
            det_arg: Path | str = (
                assets.yolo(cfg["detector"]) if cfg["detector"] in LEGACY_YOLO_DETECTORS else cfg["detector"]
            )
            tracker = PersonTracker(det_arg, device=options.device)
            tracks = tracker.track_people(
                frame_dir,
                max_people=eff_max_people,
                min_track_frames=options.min_track_frames,
                min_box_height_frac=options.min_box_height_frac,
            )
            del tracker
            _free_gpu()
            cached_tr = [
                {
                    "track_id": tr.track_id,
                    "boxes": tr.boxes,
                    "valid": tr.valid,
                    "observed": tr.observed,
                    "scores": tr.scores,
                    "prominence": tr.prominence,
                }
                for tr in tracks
            ]
            _cache_save(cache / "tracks.pt", tr_sig, cached_tr)
        else:
            tracks = [PersonTrack(**d) for d in cached_tr]

    N = len(tracks)
    all_boxes = [tr.boxes for tr in tracks]
    all_valid = [tr.valid for tr in tracks]
    log.info(
        "Tracked %d %s (%s)",
        N,
        "person" if N == 1 else "people",
        ", ".join(f"p{i:02d}:{tr.num_valid}/{T}f" for i, tr in enumerate(tracks)),
    )

    # 2. Automatic scene calibration (MoGe-2 focal length + ALL-person-masked floor normal),
    #    visual background verticals, background shake & gravity-anchored masked VO
    _report("scene_calib", 0.22)
    scene_up_cam = None
    scene_up_conf = 0.0
    kf_idxs = np.zeros((0,), dtype=np.int64)
    kf_ups = np.zeros((0, 3), dtype=np.float32)
    kf_confs = np.zeros((0,), dtype=np.float32)
    eff_f_mm = options.f_mm

    if options.scene_calib or (options.f_mm is None and options.auto_fov):
        sc_sig = {**base_sig, "static_cam": options.static_cam, "model": "moge2-vitl-normal", "n_people": N, "v": 3}
        sc_cache = _cache_load(cache / "scene_calib.pt", sc_sig)
        if sc_cache is None:
            sc = estimate_scene_calibration(
                frame_dir,
                all_boxes,
                fps=fps,
                static_cam=options.static_cam,
                device=options.device,
                valid_masks=all_valid,
            )
            sc_cache = {
                "f_px": sc.f_px,
                "f_mm": sc.f_mm,
                "up_cam": sc.up_cam,
                "up_conf": sc.up_conf,
                "kf_idxs": sc.kf_idxs,
                "kf_ups": sc.kf_ups,
                "kf_confs": sc.kf_confs,
            }
            _cache_save(cache / "scene_calib.pt", sc_sig, sc_cache)
        if options.scene_calib:
            scene_up_cam = sc_cache["up_cam"]
            scene_up_conf = float(sc_cache["up_conf"])
            kf_idxs = sc_cache["kf_idxs"]
            kf_ups = sc_cache["kf_ups"]
            kf_confs = sc_cache["kf_confs"]
        if eff_f_mm is None and options.auto_fov and sc_cache["f_mm"] is not None:
            eff_f_mm = float(sc_cache["f_mm"])
            log.info("Auto-calibrated focal length via MoGe-2: f_mm=%.2f mm (%.1f px)", eff_f_mm, sc_cache["f_px"])

    K0 = estimate_K(W, H, eff_f_mm)
    K_fullimg = np.repeat(K0[None], T, axis=0)

    f_key = round(float(eff_f_mm), 2) if eff_f_mm is not None else None
    cam_sig = {**base_sig, "static_cam": options.static_cam, "f_mm": f_key, "n_people": N}
    cam_cache = _cache_load(cache / "camera.pt", cam_sig)
    if cam_cache is None:
        v_roll, v_conf = estimate_visual_roll_from_verticals(frame_dir, all_boxes, valid_masks=all_valid)
        cam_shake = detect_background_pixel_shake(frame_dir, all_boxes, valid_masks=all_valid)
        R_w2c = (
            None
            if options.static_cam
            else estimate_camera_rotations_masked(frame_dir, all_boxes, K0, valid_masks=all_valid)
        )
        cam_cache = {"visual_roll": v_roll, "visual_conf": v_conf, "cam_shake": cam_shake, "R_w2c": R_w2c}
        _cache_save(cache / "camera.pt", cam_sig, cam_cache)
    visual_roll = cam_cache["visual_roll"]
    visual_conf = cam_cache["visual_conf"]
    cam_shake = cam_cache["cam_shake"]
    R_w2c = cam_cache["R_w2c"]
    if R_w2c is not None and options.scene_calib and len(kf_idxs) >= 2:
        R_w2c = anchor_rotations_to_scene_gravity(R_w2c, kf_idxs, kf_ups, kf_confs)

    # 3. Full-resolution 70-keypoint Sapiens2-1B (+ Flip-TTA) — model loaded ONCE across all N people!
    _report("keypoints", 0.35)
    kp2d_list: list[np.ndarray] = []
    flip_err_list: list[np.ndarray] = []
    kp_sig_base = {
        **base_sig,
        "res": cfg["sapiens2_resolution"],
        "flip_tta": cfg["flip_tta"],
        "detector": cfg["detector"],
        "has_ov": options.boxes_override is not None,
    }
    kp_caches: list[dict | None] = []
    for i, tr in enumerate(tracks):
        kp_path = cache / (f"keypoints70_p{i:02d}.pt" if multi_mode else "keypoints70.pt")
        kp_sig = {**kp_sig_base, "p_idx": i, "n_val": tr.num_valid}
        kp_caches.append(_cache_load(kp_path, kp_sig))

    if any(c is None for c in kp_caches):
        det = Sapiens2Detector70(
            assets.sapiens2,
            resolution=cfg["sapiens2_resolution"],
            flip_tta=cfg["flip_tta"],
            device=options.device,
            sam3db_repo=assets.sam3db_repo,
        )
        for i, tr in enumerate(tracks):
            if kp_caches[i] is None:
                kp_path = cache / (f"keypoints70_p{i:02d}.pt" if multi_mode else "keypoints70.pt")
                kp_sig = {**kp_sig_base, "p_idx": i, "n_val": tr.num_valid}
                kp_caches[i] = det(frame_dir, tr.boxes, valid_mask=tr.valid if not tr.valid.all() else None)
                _cache_save(kp_path, kp_sig, kp_caches[i])
        del det
        _free_gpu()

    for c in kp_caches:
        assert c is not None
        kp2d_list.append(c["kp2d"])
        flip_err_list.append(c["flip_err"])

    # 4. Batched SAM 3D Body (body + dedicated high-res hands) — model loaded ONCE across all N people!
    _report("sam3db", 0.50)
    f_tag = f"f{eff_f_mm:.1f}" if eff_f_mm is not None else "fdef"
    sam_sig_base = {
        **base_sig,
        "f_mm": f_key,
        "hands": cfg["use_hand_decoder"],
        "detector": cfg["detector"],
        "has_ov": options.boxes_override is not None,
        "hand_v": 2,
    }
    sam_inits: list[dict[str, np.ndarray] | None] = []
    for i, tr in enumerate(tracks):
        sam_path = cache / (f"sam3db_{f_tag}_p{i:02d}.pt" if multi_mode else f"sam3db_{f_tag}.pt")
        sam_sig = {**sam_sig_base, "p_idx": i, "n_val": tr.num_valid}
        sam_inits.append(_cache_load(sam_path, sam_sig))

    if any(s is None for s in sam_inits):
        sam = BatchedSAM3DBody(
            assets.sam_3d_body,
            sam3db_repo=assets.sam3db_repo,
            device=options.device,
            use_hand_decoder=cfg["use_hand_decoder"],
        )
        for i, tr in enumerate(tracks):
            if sam_inits[i] is None:
                hboxes = hand_boxes_from_mhr70(kp2d_list[i], flip_err=flip_err_list[i])
                sam_path = cache / (f"sam3db_{f_tag}_p{i:02d}.pt" if multi_mode else f"sam3db_{f_tag}.pt")
                sam_sig = {**sam_sig_base, "p_idx": i, "n_val": tr.num_valid}
                sam_inits[i] = sam(
                    frame_dir,
                    tr.boxes,
                    K_fullimg,
                    hand_boxes_2d=hboxes,
                    valid_mask=tr.valid if not tr.valid.all() else None,
                )
                _cache_save(sam_path, sam_sig, sam_inits[i])
        del sam
        _free_gpu()
    sam_inits_ready: list[dict[str, np.ndarray]] = [s for s in sam_inits if s is not None]

    # 5. Forward-backward shoe optical flow per person (background-compensated + multi-person masked)
    _report("optical_flow", 0.64)
    log.info("Computing camera-compensated shoe optical flow (%d %s)...", N, "person" if N == 1 else "people")
    shoe_flow_px_list: list[np.ndarray] = []
    shoe_flow_valid_list: list[np.ndarray] = []
    flow_sig_base = {
        **base_sig,
        "static_cam": options.static_cam,
        "res": cfg["sapiens2_resolution"],
        "flip_tta": cfg["flip_tta"],
        "detector": cfg["detector"],
        "n_people": N,
    }
    for i, tr in enumerate(tracks):
        fl_path = cache / (f"shoe_flow_p{i:02d}.pt" if multi_mode else "shoe_flow.pt")
        fl_sig = {**flow_sig_base, "p_idx": i, "n_val": tr.num_valid}
        flow_cache = _cache_load(fl_path, fl_sig)
        if flow_cache is None:
            sf_px, sf_ok = compute_shoe_optical_flow(
                frame_dir,
                kp2d_list[i],
                tr.boxes,
                cam_shake_px=cam_shake,
                static_cam=options.static_cam,
                valid_mask=tr.valid if not tr.valid.all() else None,
                all_boxes=all_boxes if N > 1 else None,
                all_valid_masks=all_valid if N > 1 else None,
            )
            flow_cache = {"flow_px": sf_px, "valid": sf_ok}
            _cache_save(fl_path, fl_sig, flow_cache)
        shoe_flow_px_list.append(flow_cache["flow_px"])
        shoe_flow_valid_list.append(flow_cache["valid"])

    # 6. Differentiable whole-sequence MHR bundle adjustment (single-person OR coupled multi-person!)
    _report("optimizing", 0.72)
    log.info(
        "Running differentiable MHR sequence optimization (%d %s, %d frames)...",
        N,
        "person" if N == 1 else "people",
        T,
    )
    mhr = MHRBodyModel(assets.sam_3d_body, sam3db_repo=assets.sam3db_repo, device=options.device)
    opt_cfg = OptimizerConfig(
        iters_stage1=cfg["iters1"],
        iters_stage2=cfg["iters2"],
        iters_stage3=cfg["iters3"],
        static_cam=options.static_cam,
        smooth_incam_s=0.0 if options.smoothing == "none" else (0.030 if options.smoothing == "both" else 0.016),
        smooth_global_s=0.0 if options.smoothing == "none" else (0.048 if options.smoothing == "both" else 0.045),
    )

    ls_idx = mhr.left_sole_verts.cpu().numpy()
    rs_idx = mhr.right_sole_verts.cpu().numpy()

    # ---- SINGLE-PERSON MODE (100% drop-in ExMR v1.2.0 layout) ----
    if not multi_mode and N == 1:
        opt_params, floor_cal, contacts = optimize_sequence(
            mhr_model=mhr,
            sam_init=sam_inits_ready[0],
            kp2d_mhr70=kp2d_list[0],
            flip_err=flip_err_list[0],
            boxes=tracks[0].boxes,
            K_fullimg=K_fullimg,
            fps=fps,
            cfg=opt_cfg,
            R_w2c=R_w2c,
            visual_roll_rad=visual_roll,
            visual_roll_conf=visual_conf,
            shoe_flow_px=shoe_flow_px_list[0],
            shoe_flow_valid=shoe_flow_valid_list[0],
            scene_up_cam=scene_up_cam,
            scene_up_conf=scene_up_conf,
        )
        wxf = compute_world_transform(
            jcoords_cam=opt_params["jcoords_cam_smooth"],
            verts_cam=opt_params["verts_cam_smooth"],
            left_sole_idx=ls_idx,
            right_sole_idx=rs_idx,
            floor_cal=floor_cal,
            contacts=contacts,
            static_cam=options.static_cam,
            R_w2c=R_w2c,
            snap_to_ground=options.snap_to_ground,
            fps=fps,
        )
        results, verts_world, rest_joints_76, reproj_err_px = _build_person_results(
            mhr, opt_params, floor_cal, contacts, wxf, tracks[0], kp2d_list[0], flip_err_list[0], K_fullimg, fps
        )

        _report("exporting", 0.88)
        save_results(results, output_dir)
        export_motion, export_fps = results["smplx_global"], fps
        if options.export_fps is not None:
            export_motion = resample_motion(results["smplx_global"], fps, options.export_fps)
            export_fps = float(options.export_fps)
        save_amass(export_motion, export_fps, output_dir / f"{stem}_amass.npz", rest_joints_76[0])
        save_bvh(export_motion, export_fps, output_dir / f"{stem}.bvh", rest_joints_76)

        if options.render:
            _report("rendering", 0.92)
            from mhr_mocap.render import render_videos

            render_videos(
                frame_dir=frame_dir,
                verts_cam=opt_params["verts_cam"],
                verts_world=verts_world,
                faces=mhr.faces,
                K=K0,
                fps=fps,
                output_dir=output_dir,
                stem=stem,
                device=options.device,
            )

        del mhr
        _free_gpu()
        if not options.keep_frames:
            shutil.rmtree(frame_dir, ignore_errors=True)
            if cut_path is not None and cut_path.is_file():
                cut_path.unlink()

        elapsed = time.perf_counter() - t_start
        run_info = {
            "backend": "mhr-mocap (MHR + SAM 3D Body + Sapiens2-1B + Differentiable Sequence BA)",
            "video": str(video_path),
            "frames": T,
            "size": [W, H],
            "fps": fps,
            "export_fps": export_fps,
            "num_people": 1,
            "multi_person": False,
            "options": {k: v for k, v in asdict(options).items() if k != "boxes_override"},
            "resolved": cfg,
            "diagnostics": {
                "elapsed_s": round(elapsed, 2),
                "eff_f_mm": round(eff_f_mm, 2) if eff_f_mm is not None else 43.27,
                "scene_up_conf": round(scene_up_conf, 3),
                "reproj_err_body21_px": round(reproj_err_px, 2),
                "floor_residual_mm": round(floor_cal.plane_residual_m * 1000.0, 2),
                "foot_contact_fraction": [round(float(x), 3) for x in contacts.foot_contact.mean(axis=0)],
                "foot_planted_fraction": [round(float(x), 3) for x in (contacts.foot_state == 1).mean(axis=0)],
                "foot_sliding_fraction": [round(float(x), 3) for x in (contacts.foot_state == 2).mean(axis=0)],
                "flight_frames": int(contacts.is_flight.sum()),
            },
        }
        run_tmp = output_dir / "run.tmp.json"
        run_tmp.write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
        os.replace(run_tmp, output_dir / "run.json")
        _report("completed", 1.0)
        log.info(
            "Done in %.1fs -> %s (reproj=%.2f px, floor_res=%.1f mm)",
            elapsed,
            output_dir,
            reproj_err_px,
            floor_cal.plane_residual_m * 1000.0,
        )
        return results

    # ---- MULTI-PERSON MODE (Shared Floor + 3D Collision Avoidance + ONE Shared World Frame!) ----
    opt_params_list, shared_floor, contacts_list, coll_diag = optimize_multi_person_scene(
        mhr_model=mhr,
        sam_inits=sam_inits_ready,
        kp2d_list=kp2d_list,
        flip_err_list=flip_err_list,
        boxes_list=all_boxes,
        valid_masks=all_valid,
        K_fullimg=K_fullimg,
        fps=fps,
        cfg=opt_cfg,
        R_w2c=R_w2c,
        visual_roll_rad=visual_roll,
        visual_roll_conf=visual_conf,
        shoe_flow_px_list=shoe_flow_px_list,
        shoe_flow_valid_list=shoe_flow_valid_list,
        scene_up_cam=scene_up_cam,
        scene_up_conf=scene_up_conf,
        interperson_collision=options.interperson_collision,
    )

    # ONE exact shared camera-to-world transform across ALL people!
    wxf_shared = compute_shared_world_transform(
        jcoords_cam_list=[p["jcoords_cam_smooth"] for p in opt_params_list],
        verts_cam_list=[p["verts_cam_smooth"] for p in opt_params_list],
        valid_masks=all_valid,
        left_sole_idx=ls_idx,
        right_sole_idx=rs_idx,
        shared_floor_cal=shared_floor,
        contacts_list=contacts_list,
        static_cam=options.static_cam,
        R_w2c=R_w2c,
        snap_to_ground=options.snap_to_ground,
        fps=fps,
    )

    _report("exporting", 0.86)
    log.info("Exporting shared scene & %d per-person BVH/AMASS/NPZ outputs -> %s", N, output_dir)
    per_person_results: list[dict] = []
    verts_world_list: list[np.ndarray] = []
    people_manifest: list[dict] = []
    reproj_errs: list[float] = []
    export_fps = float(options.export_fps) if options.export_fps is not None else float(fps)

    for i, tr in enumerate(tracks):
        p_res, v_world, rest_j76, reproj_px = _build_person_results(
            mhr,
            opt_params_list[i],
            shared_floor,
            contacts_list[i],
            wxf_shared,
            tr,
            kp2d_list[i],
            flip_err_list[i],
            K_fullimg,
            fps,
        )
        per_person_results.append(p_res)
        verts_world_list.append(v_world)
        reproj_errs.append(reproj_px)

        p_dir_name = f"person_{i:02d}"
        p_dir = output_dir / p_dir_name
        save_results(p_res, p_dir)

        export_motion = p_res["smplx_global"]
        if options.export_fps is not None:
            export_motion = resample_motion(p_res["smplx_global"], fps, options.export_fps)
        bvh_name = f"{stem}_p{i:02d}.bvh"
        amass_name = f"{stem}_p{i:02d}_amass.npz"
        save_amass(export_motion, export_fps, p_dir / amass_name, rest_j76[0])
        save_bvh(export_motion, export_fps, p_dir / bvh_name, rest_j76)

        f0, f1 = tr.frame_span
        ca = contacts_list[i]
        v_denom = max(1, tr.num_valid)
        people_manifest.append(
            {
                "id": i,
                "track_id": int(tr.track_id),
                "dir": p_dir_name,
                "results_npz": f"{p_dir_name}/results.npz",
                "results_pt": f"{p_dir_name}/results.pt",
                "bvh": f"{p_dir_name}/{bvh_name}",
                "amass": f"{p_dir_name}/{amass_name}",
                "frame_span": [f0, f1],
                "valid_frames": tr.num_valid,
                "observed_frames": tr.num_observed,
                "prominence": round(float(tr.prominence), 4),
                "reproj_err_body21_px": round(reproj_px, 2),
                "foot_contact_fraction": [round(float(ca.foot_contact[:, s].sum()) / v_denom, 3) for s in range(2)],
                "foot_planted_fraction": [round(float((ca.foot_state[:, s] == 1).sum()) / v_denom, 3) for s in range(2)],
                "foot_sliding_fraction": [round(float((ca.foot_state[:, s] == 2).sum()) / v_denom, 3) for s in range(2)],
                "flight_frames": int(ca.is_flight.sum()),
            }
        )

    # Save combined multi-person results_multi.npz & scene.json at output root
    multi_npz_tmp = output_dir / "results_multi.tmp.npz"
    np.savez(
        multi_npz_tmp,
        num_people=np.int32(N),
        track_ids=np.array([tr.track_id for tr in tracks], dtype=np.int32),
        valid_masks=np.stack(all_valid, axis=0),  # (N, T)
        observed_masks=np.stack([tr.observed for tr in tracks], axis=0),  # (N, T)
        bbx_xyxy=np.stack(all_boxes, axis=0),  # (N, T, 4)
        joints_incam=np.stack([r["joints_incam"] for r in per_person_results], axis=0),  # (N, T, 76, 3)
        joints_global=np.stack([r["joints_global"] for r in per_person_results], axis=0),  # (N, T, 76, 3)
        joints_2d=np.stack([r["joints_2d"] for r in per_person_results], axis=0),  # (N, T, 76, 2)
        foot_contact=np.stack([r["foot_contact"] for r in per_person_results], axis=0),  # (N, T, 2)
        foot_state=np.stack([r["foot_state"] for r in per_person_results], axis=0),  # (N, T, 2)
        is_flight=np.stack([r["is_flight"] for r in per_person_results], axis=0),  # (N, T)
        R_c2w=wxf_shared.R_c2w,  # (T, 3, 3)
        t_c2w=wxf_shared.t_c2w,  # (T, 3)
        K_fullimg=K_fullimg,  # (T, 3, 3)
        floor_up_cam=shared_floor.up_cam,
        floor_d_cam=np.float32(shared_floor.floor_d),
        fps=np.float32(fps),
        joint_names=np.asarray(JOINT_NAMES_76),
    )
    os.replace(multi_npz_tmp, output_dir / "results_multi.npz")

    if options.render:
        _report("rendering", 0.92)
        from mhr_mocap.render import render_multi_person_videos

        render_multi_person_videos(
            frame_dir=frame_dir,
            verts_cam_list=[p["verts_cam"] for p in opt_params_list],
            verts_world_list=verts_world_list,
            valid_masks=all_valid,
            faces=mhr.faces,
            K=K0,
            fps=fps,
            output_dir=output_dir,
            stem=stem,
            device=options.device,
        )

    del mhr
    _free_gpu()

    if not options.keep_frames:
        shutil.rmtree(frame_dir, ignore_errors=True)
        if cut_path is not None and cut_path.is_file():
            cut_path.unlink()

    elapsed = time.perf_counter() - t_start
    mean_reproj_px = float(np.mean(reproj_errs)) if reproj_errs else 0.0
    scene_manifest = {
        "schema_version": 1,
        "video": str(video_path),
        "frames": T,
        "size": [W, H],
        "fps": fps,
        "export_fps": export_fps,
        "num_people": N,
        "shared_world_frame": {
            "up_axis": "+Y",
            "floor_y": 0.0,
            "floor_up_cam": [round(float(x), 6) for x in shared_floor.up_cam],
            "floor_d_cam": round(float(shared_floor.floor_d), 5),
            "floor_residual_mm": round(shared_floor.plane_residual_m * 1000.0, 2),
        },
        "collision_refinement": coll_diag,
        "results_multi_npz": "results_multi.npz",
        "people": people_manifest,
    }
    sc_tmp = output_dir / "scene.tmp.json"
    sc_tmp.write_text(json.dumps(scene_manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(sc_tmp, output_dir / "scene.json")

    run_info = {
        "backend": "mhr-mocap (MHR + SAM 3D Body + Sapiens2-1B + Multi-Person Coupled Sequence BA)",
        "video": str(video_path),
        "frames": T,
        "size": [W, H],
        "fps": fps,
        "export_fps": export_fps,
        "num_people": N,
        "multi_person": True,
        "options": {k: v for k, v in asdict(options).items() if k != "boxes_override"},
        "resolved": cfg,
        "people": people_manifest,
        "diagnostics": {
            "elapsed_s": round(elapsed, 2),
            "num_people": N,
            "eff_f_mm": round(eff_f_mm, 2) if eff_f_mm is not None else 43.27,
            "scene_up_conf": round(scene_up_conf, 3),
            "reproj_err_body21_px": round(mean_reproj_px, 2),
            "floor_residual_mm": round(shared_floor.plane_residual_m * 1000.0, 2),
            "collision_refinement": coll_diag,
        },
    }
    run_tmp = output_dir / "run.tmp.json"
    run_tmp.write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    os.replace(run_tmp, output_dir / "run.json")
    _report("completed", 1.0)
    log.info(
        "Done in %.1fs -> %s (%d people, mean reproj=%.2f px, shared floor_res=%.1f mm)",
        elapsed,
        output_dir,
        N,
        mean_reproj_px,
        shared_floor.plane_residual_m * 1000.0,
    )

    return {
        "multi_person": True,
        "num_people": N,
        "people": per_person_results,
        "scene": scene_manifest,
        "R_c2w": wxf_shared.R_c2w,
        "t_c2w": wxf_shared.t_c2w,
        "K_fullimg": K_fullimg,
        "floor_up_cam": shared_floor.up_cam,
        "floor_d_cam": np.float32(shared_floor.floor_d),
        "fps": float(fps),
    }
